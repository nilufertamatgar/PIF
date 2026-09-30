import csv
import os
from pathlib import Path
import random

import numpy as np
import torch

import esm
import esm.inverse_folding.util

import biotite
from biotite.structure.io.pdb import PDBFile

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWYX"

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def make_logger(path, overwrite=False):
    mode = "w" if overwrite else "a"
    f = open(path, mode, buffering=1)
    def log(msg):
        f.write(msg + "\n") # line 35
        f.flush()
    return log, f

def ensure_output_paths(*paths):
    created = []
    for p in paths:
        out_dir = Path(p)
        out_dir.mkdir(parents=True, exist_ok=True)
        created.append(out_dir)
    return created[0] if len(created) == 1 else tuple(created)

def chain_id_mapping(csv_path, model):
    # model: esm_if or proteinmpnn
    if model.lower().startswith("esm"):
        key_c, val_c = "original", "esm"
    elif model.lower().startswith("protein") or model.lower().startswith("mpnn"):
        key_c, val_c = "original", "mpnn"
    else:
        raise ValueError(f"Invalid model name: {model}")
    
    csv_dict = csv_to_dict(csv_path, key_c, val_c)
    
    mapping = {}
    
    for k,v in csv_dict.items():
        if k==v or v=="-":
            continue
        mapping[k] = v
    return mapping 

# --------------
# Load PDB
# --------------
def find_pdb_path(paths, pdb_file: str, log=None):
    if isinstance(paths, str): paths = [paths]
    for root in paths:
        cand = os.path.join(root, pdb_file)
        if os.path.exists(cand):
            return cand
    if log: log(f"[Known-Issue] {pdb_file} PDB not found in provided paths! Skipping...")
    raise FileNotFoundError(f"[Error][Known] PDB not found: {pdb_file}")

def load_clean_structure(fpath, chain_id, log=None):
    try:
        structure = esm.inverse_folding.util.load_structure(fpath, chain_id)
        return structure
    except Exception as e:
        pdb = PDBFile.read(fpath)
        structure = pdb.get_structure(model=1)
        all_chains = np.unique([str(c).strip() for c in structure.chain_id])
        
        s_chain = structure[structure.chain_id == chain_id]
        aa_mask = biotite.structure.filter_amino_acids(s_chain)
        n_aa_atoms = int(np.sum(aa_mask))
        
        if n_aa_atoms == 0:
            # No Amino Acid Present in the chain
            if log:
                log(f"[Known-Issue] {Path(fpath).stem}_{chain_id} has no amino-acid residues. Skipping...")
                log(f"Resnames(Before): {np.unique(structure.res_name)}")
                log(f"Resnames(After): {np.unique(s_chain.res_name)}")
            raise RuntimeError(f"[Error][Known] Failed loading structure for {Path(fpath).stem}_{chain_id} (no residue): {str(e)}")
        else:
            if log:
                log(f"[Warning] Failed loading structure for {Path(fpath).stem}_{chain_id}: {str(e)}. Skipping...")
                log(f'Given Chain ID: {chain_id}')
                log(f"Possible Chain ID {all_chains}")
                log(f"Resnames: {np.unique(structure.res_name)}")
            raise RuntimeError(f"[Error] Failed loading structure for {Path(fpath).stem}_{chain_id}: {str(e)}")

def extract_clean_coord(structure, log=None, log_seq_id='the_sequence'):
    # return: coords (numpy.ndarray of shape (L, 3, 3)), native_sequence (str) of len L
    
    # clean structure
    DROP_HET = [atom.res_name for atom in structure if atom.hetero]
    if len(DROP_HET) > 0:
        if log: log(f"[Fixed] Dropped Heteatoms in {log_seq_id}: {DROP_HET}")
    
    #extract coord
    try:
        structure = biotite.structure.array([atom for atom in structure if not atom.hetero]) # Taken from ProteinDPO
        coords, native_sequence = esm.inverse_folding.util.extract_coords_from_structure(structure) #coords, native_sequence
        return coords, native_sequence
    except Exception as e:
        # filter again based on canonical amino acids
        aa_mask = biotite.structure.filter_canonical_amino_acids(structure) # filter GHP, 3MY etc.
        DROP_RES = np.unique(structure.res_name[~aa_mask]).tolist()
        structure = structure[aa_mask]
        
        if "PYL" in np.unique(structure.res_name):   
            structure = biotite.structure.array([atom for atom in structure if not atom.res_name == 'PYL'])
            DROP_RES.append('PYL(Additional Filter)')
        
        # unique residues in 
        res_keys = np.unique(np.stack([structure.chain_id, structure.res_id], axis=1), axis=0)

        if len(res_keys) <= 1 or len(structure) == 0:
            if log: log(f"[Known-Issue] Too few residues after filtering in {log_seq_id}: residues-{res_keys} (n={len(res_keys)}). (Filtered residues: {DROP_RES}) Skipping...")
            raise RuntimeError(f"[Error][Known] extract_coords failed for {log_seq_id} (few residue): {str(e)}") 
        else:
            try:
                coords, native_sequence = esm.inverse_folding.util.extract_coords_from_structure(structure)
                if log: log(f"[Fixed] Additionally dropped in {log_seq_id}: {DROP_RES}")
                return coords, native_sequence
            except Exception as e2:
                if log:
                    log(f"[Warning] Failed extracting coords for {log_seq_id}: {str(e2)}") 
                    log(f"{structure}")
                    log(f"resnames: {np.unique(structure.res_name)}")  
                raise RuntimeError(f"[Error] extract_coords failed for {log_seq_id}: {str(e2)}") 

def get_coords_and_sequence(fpath, chain_id, log=None):
    seq_id = f"{Path(fpath).stem}_{chain_id}"
    
    structure = load_clean_structure(fpath, chain_id, log)
    coords, native_sequence = extract_clean_coord(structure, log, seq_id)
    
    return coords, native_sequence

def find_all_chains(fpath):
    pdb = PDBFile.read(fpath)
    structure = pdb.get_structure(model=1)
    all_chains = np.unique([str(c).strip() for c in structure.chain_id])
    return all_chains

# -------------------------
# Preprocessed Coords (Ndarray)
# -------------------------
def save_preprocessed_coords(path, seq_id, coords, log=None):
    fpath = Path(path) / f"{seq_id}.npy"
    
    try:
        np.save(fpath, coords)
        if log: log(f"[Saved] {fpath}")
    except Exception as e:
        if log: log(f"[Error] Failed saving {fpath}: {e}")
        raise

def load_preprocessed_coords(path, seq_id, log=None):
    fpath = Path(path) / f"{seq_id}.npy"
    
    if not fpath.exists():
        if log: log(f"[Missing] Cache not found for {seq_id}: {fpath}")
        return None
    
    try:
        arr= np.load(fpath)
        return arr
    except Exception as e:
        if log: log(f"[Error] Failed loading {fpath}: {e}")
        return None

# --------------
# CSV Utils
# --------------
# Column Name to Index
def col_to_idx(col, header):
    if isinstance(col, int):
        return col
    try:
        return header.index(col)
    except ValueError:
        raise KeyError(f"Column '{col}' not found in CSV header: {header}")

# one-column csv
def csv_to_set(path, c=0):
    with open(path, newline='') as f:
        reader = csv.reader(f)
        header = next(reader)  # header
        c = col_to_idx(c, header) if isinstance(c, str) else c
        results = {row[c] for row in reader if len(row) > c}
    return results

# csv to dict
def csv_to_dict(path, key_c=0, val_c=1):
    result_dict = {}
    with open(path, newline='') as f:
        reader = csv.reader(f)
        header = next(reader)  # header
        key_c = col_to_idx(key_c, header) if isinstance(key_c, str) else key_c
        val_c = col_to_idx(val_c, header) if isinstance(val_c, str) else val_c
        for row in reader:
            if len(row) > max(key_c, val_c):
                result_dict[row[key_c]] = row[val_c]
    return result_dict