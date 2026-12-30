import logging

from rdkit import Chem
from rdkit.Chem import rdChemReactions


# Atom 1 is alpha to the activating group. Attach sulfur to beta (atom 2).
# The charged carbon is the tether marker expected by Meeko, not a physical charge.
_ADDITIONS = [
    rdChemReactions.ReactionFromSmarts(
        alkene + '.[S:3]-[C:4]-[C:5]>>[C:1]-[C:2]-[S:3]-[C:4]-[CH1-2:5]'
    )
    for alkene in (
        '[C;$([C]-C(=O)),$([C]-S(=O)(=O)):1]=[C:2]',
        '[C:1]=[CH2:2]',  # Prefer the terminal carbon for other alkenes.
        '[C:1]=[C:2]',    # Retain input-order fallback for internal alkenes.
    )
]
_TETHER = Chem.MolFromSmarts('[CH-2]C')


def cys_Michael_addition(reactant):
    mol = Chem.MolFromSmiles(reactant)
    if mol is None:
        raise ValueError('invalid SMILES')
    for reaction in _ADDITIONS:
        products = reaction.RunReactants((mol, Chem.MolFromSmiles('SCC')))
        if products:
            product = products[0][0]
            break
    else:
        raise ValueError('no supported C=C bond (alkynes and nitriles are unsupported)')

    Chem.SanitizeMol(product)
    ligand = Chem.DeleteSubstructs(product, Chem.MolFromSmiles('*'))
    ligand_smi = Chem.MolToSmiles(ligand)
    # Return indices in the atom order of the serialized ligand.
    ligand = Chem.MolFromSmiles(ligand_smi)
    match = ligand.GetSubstructMatch(_TETHER) if ligand is not None else ()
    if not match:
        raise ValueError('product lacks the [CH-2]C docking tether')
    ca_idx, cb_idx = match
    return Chem.MolToSmiles(product), ligand_smi, [cb_idx, ca_idx]


def processing(w_vocab):
    failed, ligindices, ligsmiles, warheads = [], [], [], []
    for smi in w_vocab:
        smi = smi.strip()
        try:
            warhead, ligsmile, ligindex = cys_Michael_addition(smi)
        except (ValueError, RuntimeError) as exc:
            logging.warning('Skipping covalent warhead %s (%s)', smi, exc)
            failed.append(smi)
            continue
        ligindices.append(ligindex)
        ligsmiles.append(ligsmile)
        warheads.append(warhead)

    return warheads, ligsmiles, ligindices, failed
