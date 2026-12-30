from rdkit import Chem
from rdkit.Chem import Lipinski, Descriptors, Crippen


def rule_of_five(smis):
    scores = []
    for smi in smis:
        mol = Chem.MolFromSmiles(smi)
        scores.append(scoring(Descriptors.MolWt(mol), Lipinski.NumHDonors(mol),
                              Lipinski.NumHAcceptors(mol), Crippen.MolLogP(mol),
                              Lipinski.NumRotatableBonds(mol)))
    return scores


def scoring(wm,hd,ha,logp,nrb):
      score = 0
      if 400<wm<500:
            score += 1
      if wm>620 or wm<300:
            score -= 2

      if hd<5:
            score += 1
      if hd>=5:
            score -= 2

      if ha <10:
            score += 1
      if ha >=10:
            score -= 2

      if logp <5:
            score += 1
      if logp >5:
            score -= 2

      if nrb <10:
            score += 1
      if nrb >=10:
            score -= 2

      return score

# score = rule_of_five(smi)
# print(score)