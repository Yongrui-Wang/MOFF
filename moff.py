import time
from copy import deepcopy
import itertools
import math

import os

import numpy as np
from rdkit import Chem

import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.optim import Adam, lr_scheduler, AdamW
from torch.autograd import Variable
from tensorboardX import SummaryWriter
import torch.nn.init as init

import gym

import models.core_motif as core
from gym_molecule.envs.env_utils_graph import FRAG_VOCAB, ATOM_VOCAB, FRAG_VOCAB_MOL

from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm


def delete_multiple_element(list_object, indices):
    indices = sorted(indices, reverse=True)
    for idx in indices:
        if idx < len(list_object):
            list_object.pop(idx)


def get_att_points(mol):
    att_points = []
    for a in mol.GetAtoms():
        if a.GetSymbol() == '*':
            att_points.append(a.GetIdx())
    return att_points


def lipinski_reward(ds, qed, sa, ds_history, sa_history):
    """Bound each standardized score and keep failed docking results at zero."""
    def scale(values, history, direction):
        reference = np.asarray(history, dtype=float)
        reference = reference[np.isfinite(reference)]
        if not reference.size:
            return np.full_like(values, 0.5, dtype=float)
        std = reference.std()
        z = (values - reference.mean()) / (std if std > 1e-8 else 1.0)
        return 1.0 / (1.0 + np.exp(-direction * np.clip(z, -30, 30)))

    valid = (ds != 0) & np.isfinite(ds) & np.isfinite(qed) & np.isfinite(sa)
    reward = 10 * scale(ds, ds_history, 1) * qed * scale(sa, sa_history, -1)
    return np.where(valid, reward, 0.0)


def action_log_prob(log_probs, actions, dims):
    """Sum the three selected conditional log probabilities for each transition."""
    actions = actions.reshape(-1, 3).long()
    return sum(head.gather(1, actions[:, i:i+1]).squeeze(1)
               for i, head in enumerate(log_probs.split(dims, dim=1)))


class ReplayBuffer:
    """
    A simple FIFO experience replay buffer for SAC agents.
    """

    def __init__(self, obs_dim, act_dim, size):
        self.obs_buf = []  # o
        self.obs2_buf = []  # o2
        self.act_buf = np.zeros((size, 3), dtype=np.int32)  # ac
        self.rew_buf = np.zeros(size, dtype=np.float32)  # r
        self.done_buf = np.zeros(size, dtype=np.float32)  # d

        self.ac_prob_buf = []
        self.log_ac_prob_buf = []

        self.ac_first_buf = []
        self.ac_second_buf = []
        self.ac_third_buf = []
        self.o_embeds_buf = []

        self.ptr, self.size, self.max_size = 0, 0, size
        self.done_location = []

        self.n = []

        # Active learning buffer
        self.sampling_buf = np.zeros(size, dtype=np.float32)  # r
        self.scaler = MinMaxScaler()

        # annealing effect
        self.frame = 1
        self.alpha = 0.6
        self.beta_start = 0.4
        self.beta_frames = int(1e5)

    def _list_buffers(self):
        return (self.obs_buf, self.obs2_buf, self.ac_prob_buf, self.log_ac_prob_buf,
                self.ac_first_buf, self.ac_second_buf, self.ac_third_buf, self.o_embeds_buf, self.n)

    def store(self, obs, act, rew, next_obs, done, ac_prob, log_ac_prob, \
              ac_first_prob, ac_second_hot, ac_third_prob, \
              o_embeds, sampling_score, n):
        # Lists and arrays must overwrite the same physical slot on wraparound.
        if self.size == self.max_size and self.ptr in self.done_location:
            # Keep the reward batch in episode order even if a pending sample expired.
            self.done_location[self.done_location.index(self.ptr)] = None
        values = (obs, next_obs, ac_prob, log_ac_prob, ac_first_prob, ac_second_hot,
                  ac_third_prob, o_embeds, n)
        for buf, value in zip(self._list_buffers(), values):
            if self.size == self.max_size:
                buf[self.ptr] = value
            else:
                buf.append(value)

        self.act_buf[self.ptr] = act
        self.rew_buf[self.ptr] = rew
        self.done_buf[self.ptr] = done
        self.sampling_buf[self.ptr] = sampling_score

        if done:
            self.done_location.append(self.ptr)
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def rew_store(self, rew, intr_rew, batch_size=32):
        """Apply delayed rewards and discard failed terminal transitions."""
        rew = np.asarray(rew).reshape(-1)
        intr_rew = np.asarray(intr_rew).reshape(-1)
        if not len(rew) == len(intr_rew) == len(self.done_location):
            raise ValueError("Expected one reward and priority per completed episode")

        zero_ptrs = set()
        for idx, reward, priority in zip(self.done_location, rew, intr_rew):
            if idx is None:
                continue
            if reward == 0:
                zero_ptrs.add(idx)
            else:
                self.rew_buf[idx] += reward
                self.sampling_buf[idx] = priority
        self.done_location.clear()
        if not zero_ptrs:
            return

        # Compact in FIFO order without shrinking the preallocated NumPy arrays.
        oldest = self.ptr if self.size == self.max_size else 0
        keep = np.delete(np.arange(self.size), list(zero_ptrs))
        oldest -= sum(i < oldest for i in zero_ptrs)
        for buf in self._list_buffers():
            delete_multiple_element(buf, zero_ptrs)
            if oldest:
                buf[:] = buf[oldest:] + buf[:oldest]
        keep = np.roll(keep, -oldest)
        for buf in (self.act_buf, self.rew_buf, self.done_buf, self.sampling_buf):
            buf[:len(keep)] = buf[keep]
        self.size = self.ptr = len(keep)

    def _sampling_weights(self, scores):
        weights = self.scaler.fit_transform(scores.reshape(-1, 1)).reshape(-1)
        total = weights.sum()
        if total == 0:
            return np.full_like(weights, 1.0 / len(weights))
        return weights / total

    def sample_batch(self, device, t, batch_size=32):

        # Weighted Sampling
        sampling_score = deepcopy(self.sampling_buf[:self.size]) ** self.alpha

        # Normalize importance_sampling weight
        sampling_score = self._sampling_weights(sampling_score)

        idxs = np.random.choice([i for i in range(len(sampling_score))],
                                size=batch_size, p=sampling_score)

        # Weighted sampling with Uncertainty calculation Every step

        sampling_score_batch = sampling_score[idxs]
        # Importance Correction
        beta = self.beta_by_frame(t)
        sampling_score_batch = (t * sampling_score_batch + 1e-12) ** (-beta)
        # normalize importance
        sampling_score_batch = self._sampling_weights(sampling_score_batch)
        sampling_score_batch = torch.as_tensor(sampling_score_batch, dtype=torch.float32).to(device)
        obs_batch = [self.obs_buf[idx] for idx in idxs]
        obs2_batch = [self.obs2_buf[idx] for idx in idxs]

        ac_prob_batch = [self.ac_prob_buf[idx] for idx in idxs]
        log_ac_prob_batch = [self.log_ac_prob_buf[idx] for idx in idxs]

        ac_first_batch = torch.stack([self.ac_first_buf[idx] for idx in idxs]).squeeze(1)
        ac_second_batch = torch.stack([self.ac_second_buf[idx] for idx in idxs]).squeeze(1)
        ac_third_batch = torch.stack([self.ac_third_buf[idx] for idx in idxs]).squeeze(1)
        o_g_emb_batch = torch.stack([self.o_embeds_buf[idx][2] for idx in idxs]).squeeze(1)

        act_batch = torch.as_tensor(self.act_buf[idxs], dtype=torch.float32).unsqueeze(-1).to(device)
        rew_batch = torch.as_tensor(self.rew_buf[idxs], dtype=torch.float32).to(device)
        done_batch = torch.as_tensor(self.done_buf[idxs], dtype=torch.float32).to(device)

        n_batch = [self.n[idx] for idx in idxs]

        batch = dict(obs=obs_batch,
                     obs2=obs2_batch,
                     act=act_batch,
                     rew=rew_batch,
                     done=done_batch,
                     ac_prob=ac_prob_batch,
                     log_ac_prob=log_ac_prob_batch,

                     ac_first=ac_first_batch,
                     ac_second=ac_second_batch,
                     ac_third=ac_third_batch,
                     o_g_emb=o_g_emb_batch,
                     idxs=idxs,
                     sampling_score=sampling_score_batch,

                     n=n_batch)
        return batch

    def update_priorities(self, batch_indices, batch_priorities):
        for idx, prio in zip(batch_indices, batch_priorities):
            self.sampling_buf[idx] = prio

    def beta_by_frame(self, frame_idx):
        """
        Linearly increases beta from beta_start to 1 over time from 1 to beta_frames.

        3.4 ANNEALING THE BIAS (Paper: PER)
        We therefore exploit the flexibility of annealing the amount of importance-sampling
        correction over time, by defining a schedule on the exponent
        that reaches 1 only at the end of
        learning. In practice, we linearly anneal
        from its initial value
        0 to 1
        """
        return min(1.0, self.beta_start + frame_idx * (1.0 - self.beta_start) / self.beta_frames)


def xavier_uniform_init(m):
    if type(m) == nn.Linear:
        torch.nn.init.xavier_uniform_(m.weight)


def initialize_parameters(model):
    for name, param in model.named_parameters():
        if ('weight' in name) and \
                all(gnn not in name for gnn in ["gin", "gat", "sage"]):
            nn.init.xavier_normal_(param)
        elif 'bias' in name and \
                all(gnn not in name for gnn in ["gin", "gat", "sage"]):
            nn.init.zeros_(param)

def initialize_all_parameters(model):
    for name, param in model.named_parameters():
        if 'weight' in name:
            nn.init.xavier_normal_(param)
        elif 'bias' in name:
            nn.init.zeros_(param)

def xavier_normal_init(m):
    if type(m) == nn.Linear:
        torch.nn.init.xavier_normal_(m.weight)


class sac:
    """
    Soft Actor-Critic (SAC)
    """

    def __init__(self, writer, args, env_fn, actor_critic=core.GNNActorCritic, ac_kwargs=dict(), seed=0,
                 steps_per_epoch=4000, epochs=100, replay_size=int(1e6), gamma=0.99,
                 polyak=0.995, lr=1e-3, alpha=0.2, batch_size=100, start_steps=500,
                 update_after=100, update_every=50, update_freq=50, expert_every=5, num_test_episodes=10,
                 max_ep_len=1000,
                 save_freq=1, train_alpha=True):
        super().__init__()
        self.device = args.device

        torch.manual_seed(seed)
        np.random.seed(seed)
        self.gamma = gamma
        self.polyak = polyak
        self.num_test_episodes = num_test_episodes
        self.writer = writer
        self.fname = 'molecule_gen/' + args.name_full + '.csv'
        self.test_fname = 'molecule_gen/' + args.name_full + '_test.csv'
        self.save_name = './ckpt/' + args.name_full + '_'
        self.steps_per_epoch = steps_per_epoch
        self.epochs = epochs
        self.batch_size = batch_size
        self.replay_size = replay_size
        self.start_steps = start_steps
        self.max_ep_len = args.max_action
        self.update_after = update_after
        self.update_every = update_every
        self.update_freq = update_freq
        self.docking_every = max(1, update_every // 2)
        self.save_freq = save_freq
        self.train_alpha = train_alpha

        self.pretrain_q = -1

        self.env, self.test_env = env_fn, deepcopy(env_fn)

        self.obs_dim = args.emb_size * 2
        self.act_dim = len(FRAG_VOCAB) - 1

        # intrinsic reward
        self.intr_rew = args.intr_rew
        self.intr_rew_ratio = args.intr_rew_ratio

        self.ac1_dims = 40
        self.ac2_dims = len(FRAG_VOCAB)
        self.ac3_dims = 40

        self.action_dims = [self.ac1_dims, self.ac2_dims, self.ac3_dims]

        self.target_entropy = args.target_entropy

        self.log_alpha = torch.tensor([np.log(alpha)], requires_grad=train_alpha)
        alpha = self.log_alpha.exp().item()

        # Create actor-critic module and target networks
        self.ac = actor_critic(self.env, args).to(args.device)

        self.munchausen = args.munchausen
        self.m_tau = 0.03
        self.m_alpha = 0.9
        self.lo = -1

        self.step_list = args.step_list

        self.loss_q_list = []

        if args.load == 1:
            fname = args.name_full_load
            state = torch.load(fname, map_location=self.device)
            if (isinstance(self.ac, core.GNNActorCritic) and
                    state['q1.qpred_layer.0.weight'].size(1) == self.ac.q1.d + 3):
                self.ac.q1 = core.GNNQFunction(args, paper_vocab=True).to(self.device)
                self.ac.q2 = core.GNNQFunction(args, paper_vocab=True).to(self.device)
            self.ac.load_state_dict(state)
            print(f"loaded model {fname} successfully")
        else:
            self.ac.apply(xavier_normal_init)
        self.ac_targ = deepcopy(self.ac).eval()

        # Freeze target networks with respect to optimizers (only update via polyak averaging)
        for p in self.ac_targ.parameters():
            p.requires_grad = False

        for q in self.ac.parameters():
            q.requires_grad = True

        # Experience buffer
        self.replay_buffer = ReplayBuffer(obs_dim=self.obs_dim, act_dim=self.act_dim, size=replay_size)

        # Count variables (protip: try to get a feel for how different size networks behave!)
        self.var_counts = tuple(core.count_vars(module) for module in [self.ac.pi, self.ac.q1, self.ac.q2])
        self.iter_so_far = 0
        self.ep_so_far = 0

        ## OPTION1: LEARNING RATE
        pi_lr = args.init_pi_lr
        q_lr = args.init_q_lr

        alpha_lr = args.init_alpha_lr
        d_lr = 1e-3

        p_lr = args.init_p_lr


        ## OPTION2: OPTIMIZER SETTING
        self.pi_params = list(self.ac.pi.parameters())
        self.q_params = list(self.ac.q1.parameters()) + list(self.ac.q2.parameters()) + list(self.ac.embed.parameters())
        self.p_params = list(self.ac.p.parameters())
        self.alpha_params = [self.log_alpha]

        self.emb_params = list(self.ac.embed.parameters())


        self.pi_optimizer = Adam(self.pi_params, lr=pi_lr, weight_decay=1e-4)
        self.q_optimizer = Adam(self.q_params, lr=q_lr, weight_decay=1e-4)
        self.p_optimizer = Adam(self.p_params, lr=p_lr, weight_decay=1e-4)
        self.alpha_optimizer = Adam(self.alpha_params, lr=alpha_lr, eps=1e-4)

        # self.q_scheduler = lr_scheduler.ReduceLROnPlateau(self.q_optimizer, factor=0.1, patience=768)
        # self.pi_scheduler = lr_scheduler.ReduceLROnPlateau(self.pi_optimizer, factor=0.3, patience=768)
        # self.p_scheduler = lr_scheduler.ReduceLROnPlateau(self.p_optimizer, factor=0.3, patience=8, min_lr=1e-9)

        self.q_scheduler = lr_scheduler.ReduceLROnPlateau(self.q_optimizer, factor=0.1, patience=768)
        self.pi_scheduler = lr_scheduler.ReduceLROnPlateau(self.pi_optimizer, factor=0.3, patience=768)
        self.p_scheduler = lr_scheduler.ReduceLROnPlateau(self.p_optimizer, factor=0.1, patience=500)

        self.L2_loss = torch.nn.MSELoss()

        torch.set_printoptions(profile="full")
        self.possible_bonds = [Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE, Chem.rdchem.BondType.TRIPLE] ##

        # active learning
        self.dropout = args.dropout
        self.active_learning = args.active_learning

        self.alpha_start = self.start_steps  # + 3000
        self.alpha_end = self.start_steps + 30000  # + 7000
        self.alpha_max = args.alpha_max
        self.alpha_min = args.alpha_min
        self.lipinski = args.lipinski_rew
        self.t = 0

        print("p_p_num:",sum(p.numel() for p in self.p_params if p.requires_grad),"/",
              "q_p_num:",sum(p.numel() for p in self.q_params if p.requires_grad),"/",
              "emb_p_num:",sum(p.numel() for p in self.emb_params if p.requires_grad),"/",
              "pi_p_num:",sum(p.numel() for p in self.pi_params if p.requires_grad),"/")

        # _m in
        # for param in self.ac.parameters():
        #     if len(param.size()) > 1:  # 只对具有多个元素的参数进行初始化
        #         init.xavier_normal_(param)
        tm = time.localtime(time.time())
        self.init_tm = time.strftime('_%Y-%m-%d_%I.%M.%S-%p', tm)

    def _alpha(self):
        return float(np.clip(self.log_alpha.exp().item(), self.alpha_min, self.alpha_max))

    def compute_loss_q(self, data):
        ac_first, ac_second, ac_third = data['ac_first'], data['ac_second'], data['ac_third']
        sampling_score = data['sampling_score']
        self.ac.q1.train()
        self.ac.q2.train()
        _, _, o_g_emb = self.ac.embed(data['obs'])
        q1 = self.ac.q1(o_g_emb, ac_first, ac_second, ac_third).squeeze(-1)
        q2 = self.ac.q2(o_g_emb.detach(), ac_first, ac_second, ac_third).squeeze(-1)

        with torch.no_grad():
            backup = data['rew'].clone()
            if self.munchausen:
                log_probs = torch.cat(data['log_ac_prob'], dim=0)
                log_pi_a = action_log_prob(log_probs, data['act'], self.action_dims)
                backup += self.m_alpha * (self.m_tau * log_pi_a).clamp(self.lo, 0)

            # Terminal graphs may have no attachment point and never bootstrap.
            live = (data['done'] == 0).nonzero(as_tuple=True)[0]
            if live.numel():
                indices = live.tolist()
                o2 = [data['obs2'][i] for i in indices]
                next_steps = [data['n'][i] + 1 for i in indices]
                g, nodes, graphs = self.ac.embed(o2)
                cands = self.ac.embed(self.ac.pi.cand)
                a2, (_, log_a2_prob), heads = self.ac.pi(graphs, nodes, g, cands, next_steps)
                q1_next = self.ac_targ.q1(graphs, *heads)
                q2_next = self.ac_targ.q2(graphs, *heads)
                q_next = torch.minimum(q1_next, q2_next).squeeze(-1)
                log_pi_next = action_log_prob(log_a2_prob, a2, self.action_dims)
                backup[live] += self.gamma * (q_next - self._alpha() * log_pi_next)

        # MSE loss against Bellman backup

        loss_q1 = ((q1 - backup) ** 2 * sampling_score).mean()
        loss_q2 = ((q2 - backup) ** 2 * sampling_score).mean()
        loss_q = loss_q1 + loss_q2
        # print('Q loss', loss_q1, loss_q2, loss_q)
        # print('back up', backup[:10])
        # print('q1', q1[:10])

        return loss_q

    # Set up function for computing SAC pi loss
    def compute_loss_pi(self, data):
        sampling_score = data['sampling_score']

        with torch.no_grad():
            o_embeds = self.ac.embed(data['obs'])
            o_g, o_n_emb, o_g_emb = o_embeds
            cands = self.ac.embed(self.ac.pi.cand)

        _, (ac_prob, log_ac_prob), (ac_first, ac_second, ac_third) = \
            self.ac.pi(o_g_emb, o_n_emb, o_g, cands, data['n'])

        q1_pi = self.ac.q1(o_g_emb, ac_first, ac_second, ac_third)
        q2_pi = self.ac.q2(o_g_emb, ac_first, ac_second, ac_third)
        q_pi = torch.min(q1_pi, q2_pi)

        loss_policy = torch.mean(-q_pi.squeeze(-1) * sampling_score)
        alpha = self._alpha()
        # The three heads are normalized separately. Their entropies add, avoiding
        # a batch x 40 x vocabulary x 40 Cartesian product.
        expected_log_pi = (ac_prob * log_ac_prob).sum(dim=1)
        loss_entropy = (alpha * expected_log_pi * sampling_score).mean()
        loss_alpha = -(sampling_score * self.log_alpha.to(self.device) *
                       (expected_log_pi + self.target_entropy).detach()).mean()

        # Record things
        if self.writer is not None:
            self.writer.add_scalar("Entropy", -expected_log_pi.mean(),
                                   self.iter_so_far)
            self.writer.add_scalar("Alpha", alpha, self.iter_so_far)

        return loss_entropy, loss_policy, loss_alpha, q_pi

    def compute_intr_loss_rew(self, ob, rew):
        pred = self.ac.p(ob).squeeze(-1)
        rew = torch.tensor(rew).to(self.device).float()
        rew_intr = torch.abs(pred - rew).cpu().detach().numpy()
        loss_p = self.L2_loss(pred, rew).float()
        return loss_p, rew_intr

    def compute_intr_rew(self, ob, rew):
        with torch.no_grad():
            pred = self.ac.p(ob).squeeze(-1)
            rew = rew.detach().to(self.device).float().reshape(-1)
            rew_intr = torch.abs(pred - rew).cpu().detach().numpy()
        return rew_intr

    def update(self, data, j):
        if j == 0:
            self.loss_q_list, self.loss_policy_list, \
            self.q_pi_list, self.loss_entropy_list = [], [], [], []

        # First run one gradient descent step for Q1 and Q2
        ave_pi_grads, ave_q_grads = [], []
        # ==========================
        # critic update
        # ==========================
        loss_q = self.compute_loss_q(data)  # loss_q --> qt - (r + qt+1)     loss_q1 + loss_q2
        self.q_optimizer.zero_grad()
        loss_q.backward()
        clip_grad_norm_(self.q_params, 5)
        for q in list(self.q_params):
                ave_q_grads.append(q.grad.abs().mean().item())
        self.writer.add_scalar("grad_q", np.array(ave_q_grads).mean(), self.iter_so_far)
        self.q_optimizer.step()
        self.q_scheduler.step(loss_q)

        self.loss_q_list.append(loss_q.item())

        # Freeze Q-networks so you don't waste computational effort
        # computing gradients for them during the policy learning step.
        for q in self.q_params:  # Freeze
            q.requires_grad = False
        # ==========================
        # policy net update
        # ==========================
        loss_entropy, loss_policy, loss_alpha, q_pi = self.compute_loss_pi(data)
        self.loss_policy_list.append(loss_policy.item())
        self.loss_entropy_list.append(loss_entropy.item())
        self.q_pi_list.append(q_pi.mean().item())

        loss_pi = loss_entropy + loss_policy
        self.pi_optimizer.zero_grad()
        loss_pi.backward()
        clip_grad_norm_(self.pi_params, 5)
        for p in self.pi_params:
            ave_pi_grads.append(p.grad.abs().mean().item())
        self.writer.add_scalar("grad_pi", np.array(ave_pi_grads).mean(), self.iter_so_far)


        if (j+1) % 256 == 0:
            print(j+1)
            print("loss_q_mean {}".format(round(sum(self.loss_q_list)/len(self.loss_q_list), 4)),",",
                  "loss_policy {}".format(round(sum(self.loss_policy_list)/len(self.loss_policy_list), 4)),",",
                  "loss_entropy {}".format(round(sum(self.loss_entropy_list)/len(self.loss_entropy_list), 4)),",",
                  "q_pi {}".format(round(sum(self.q_pi_list)/len(self.q_pi_list), 4)))
            print("grad_pi {:.4g}".format(np.array(ave_pi_grads).mean()),",",
                  "grad_q {:.4g}".format(np.array(ave_q_grads).mean()))
            print("pi_lr {:.3g}".format(self.pi_optimizer.param_groups[-1]["lr"]))
            print("q_lr {:.3g}".format(self.q_optimizer.param_groups[-1]["lr"]))
        self.pi_optimizer.step()
        self.pi_scheduler.step(loss_policy)

        if self.train_alpha:
            if self.alpha_end > self.t >= self.alpha_start:
                self.alpha_optimizer.zero_grad()
                loss_alpha.backward()
                self.alpha_optimizer.step()

        # Unfreeze Q-networks so you can optimize it at next DDPG step.
        for p in self.q_params:
            p.requires_grad = True

        # Record things
        if self.writer is not None:
            self.writer.add_scalar("loss_Q", loss_q.item(), self.iter_so_far)
            self.writer.add_scalar("loss_Pi", loss_pi.item(), self.iter_so_far)
            self.writer.add_scalar("loss_Policy", loss_policy.item(), self.iter_so_far)
            self.writer.add_scalar("loss_Ent", loss_entropy.item(), self.iter_so_far)
            self.writer.add_scalar("loss_alpha", loss_alpha.item(), self.iter_so_far)

        # Finally, update target networks by polyak averaging.

        with torch.no_grad():
            for p, p_targ in zip(self.ac.parameters(), self.ac_targ.parameters()):
                # NB: We use an in-place operations "mul_", "add_" to update target
                # params, as opposed to "mul" and "add", which would make new tensors.
                p_targ.data.mul_(self.polyak)
                p_targ.data.add_((1 - self.polyak) * p.data)

    def get_action(self, o, deterministic=False):
        return self.ac.act(o, deterministic)

    def train(self):
        # Prepare for interaction with environment
        total_steps = self.steps_per_epoch * self.epochs
        o = self.env.reset()
        ob_list = []
        use_predictor = self.active_learning in ("freed_pe", "kingrose", "moff")
        DSs, SAs = [], []

        # Main loop: collect experience in env and update/log each epoch
        for t in range(total_steps):
            self.t = t
            with torch.no_grad():
                cands = self.ac.embed(self.ac.pi.cand)
                o_embeds = self.ac.embed([o])
                o_g, o_n_emb, o_g_emb = o_embeds
                if t > self.start_steps:
                    ac, (ac_prob, log_ac_prob), (ac_first, ac_second, ac_third) = \
                        self.ac.pi(o_g_emb, o_n_emb, o_g, cands, self.env.n)
                    # print(ac, ' pi')
                else:
                    ac = self.env.sample_motif(self.env.n, self.step_list)[np.newaxis]
                    (ac_prob, log_ac_prob), (ac_first, ac_second, ac_third) = \
                        self.ac.pi.sample(ac[0], o_g_emb, o_n_emb, o_g, cands, self.env.n)
                    # print(ac, 'sample')
            if torch.is_tensor(ac):
                ac = ac.detach().cpu().numpy()
            step = self.env.n
            o2, r, d, _ = self.env.step(ac)
            priority = 1.0
            if use_predictor and not d:
                with torch.no_grad():
                    q_pred = torch.minimum(self.ac.q1(o_g_emb, ac_first, ac_second, ac_third),
                                           self.ac.q2(o_g_emb, ac_first, ac_second, ac_third))
                    priority = self.compute_intr_rew([o], q_pred).item()

            self.replay_buffer.store(o, ac[0], r, o2, d, ac_prob, log_ac_prob,
                                     ac_first, ac_second, ac_third, o_embeds, priority, step)
            if d:
                # The docking score describes the graph after the final addition.
                ob_list.append(o2)
                self.ep_so_far += 1
                o = self.env.reset()
            else:
                o = o2

            dock_now = (t > 1 and t % self.docking_every == 0) or t == total_steps - 1
            if dock_now and self.env.smile_list:
                n_smi = len(self.env.smile_list)
                if n_smi != len(ob_list) or n_smi != len(self.replay_buffer.done_location):
                    raise ValueError("Terminal graphs and pending docking samples are out of sync")
                DS = np.asarray(self.env.reward_batch())
                if len(DS) != n_smi:
                    raise ValueError("Expected one docking result per molecule")
                if self.lipinski:
                    QED, SA = self.env.SAandQEDscores()
                    if t <= self.update_after or not DSs:
                        valid = (DS != 0) & np.isfinite(DS) & np.isfinite(SA)
                        DSs.extend(DS[valid])
                        SAs.extend(SA[valid])
                    ext_rew = lipinski_reward(DS, QED, SA, DSs, SAs)
                else:
                    ext_rew = DS

                if use_predictor:
                    loss_p, intr_rew = self.compute_intr_loss_rew(ob_list, ext_rew)
                    if torch.isfinite(loss_p):
                        self.p_optimizer.zero_grad()
                        loss_p.backward()
                        clip_grad_norm_(self.p_params, 5)
                        self.p_optimizer.step()
                        self.p_scheduler.step(loss_p)
                        if self.writer:
                            self.writer.add_scalar("loss_Actives", loss_p.item(), self.iter_so_far)
                            self.writer.add_scalar("EpActiveRet", intr_rew.mean(), self.iter_so_far)
                else:
                    intr_rew = np.ones_like(ext_rew)

                self.replay_buffer.rew_store(ext_rew, intr_rew, self.docking_every)
                ob_list.clear()
                with open(self.fname[:-3] + self.init_tm + '.csv', 'a') as f:
                    for i, smi in enumerate(self.env.smile_list):
                        if self.lipinski:
                            f.write(f'{smi},{DS[i]},{QED[i]:.3f},{SA[i]:.3f},{ext_rew[i]:.3f},{t}\n')
                        else:
                            f.write(f'{smi},{ext_rew[i]},{t}\n')
                if self.writer:
                    n_nonzero_smi = np.count_nonzero(ext_rew)
                    self.writer.add_scalar("EpRet", sum(ext_rew) / max(1, n_nonzero_smi), self.iter_so_far)
                self.env.reset_batch()

            # Update handling
            if self.replay_buffer.size and t >= self.update_after and t % self.update_every == 0:
                print('------update {}-------'.format(t))

                t_update = time.time()
                for j in tqdm(range(self.update_every)):
                    s_update = time.time()
                    batch = self.replay_buffer.sample_batch(self.device, self.t, self.batch_size)

                    self.update(data=batch, j=j)

                    if not use_predictor:
                        continue
                    with torch.no_grad():
                        _, _, o_g_pred = self.ac.embed(batch['obs'])
                        heads = (batch['ac_first'], batch['ac_second'], batch['ac_third'])
                        q_pred = torch.minimum(self.ac.q1(o_g_pred, *heads),
                                               self.ac.q2(o_g_pred, *heads)).squeeze(-1)
                        terminal = batch['done'].bool()
                        targets = torch.where(terminal, batch['rew'], q_pred)
                        observations = [o2 if done else o for o, o2, done in
                                        zip(batch['obs'], batch['obs2'], terminal.tolist())]
                        priorities = self.compute_intr_rew(observations, targets)
                        self.replay_buffer.update_priorities(batch['idxs'], priorities)
                    if (j+1) % 257 == 0:
                        print('update2 time: {}'.format(round((time.time() - s_update), 4)))
                        print("------------------------------------------")
                dt_update = time.time()
                print('total update time: {}'.format(round((time.time() - t_update), 4)))
                print("alpha: {}".format(round(self.log_alpha.exp().item(), 5)))


            # End of epoch handling
            if (t + 1) % self.steps_per_epoch == 0:
                epoch = (t + 1) // self.steps_per_epoch

            # Save model
            if (t % self.save_freq == 0) or (t == self.epochs):
                fname = self.save_name + f'{self.iter_so_far}'
                torch.save(self.ac.state_dict(), fname + "_rl")
                print('model saved!', fname)
            self.iter_so_far += 1
