# Deep3D-DTA: A Deep-Learning Framework for Predicting Binding Affinity by Leveraging 3D Structural Representations of Drug and Target
🧬 Paper ["Deep3D-DTA: A Deep-Learning Framework for Predicting Binding Affinity by Leveraging 3D Structural Representations of Drug and Target"](https://doi.org/10.1007/s12539-026-00839-2) published in Jnterdiscip Sci: Comput Life Sci. The published article is freely available via [the link](https://rdcu.be/forIN). A deep learning framework based on 3D molecular structures, graph neural networks, and attention mechanisms for predicting binding affinity between drugs and protein targets. 

## 🚀 Quick Start

### Environment Setup

```bash
# Clone the project
git clone https://github.com/ShiLab-GitHub/Deep3D-DTA
cd Deep3D-DTA

# Install dependencies
pip install torch torchvision torch-geometric
pip install dgl dgllife rdkit-pypi
pip install transformers scikit-learn biopython
```

### Pre-trained Model Download
The download links for pre-trained models are saved in the `inputs/` folder, including but not limited to:
- **ESM-2 Series**: Large-scale pre-trained models for protein sequence representation learning
- **ProtBERT Series**: BERT-based protein language models

Please download the corresponding model files locally according to the links for feature extraction and model initialization.


### Data Preprocessing

```bash
# Run data preprocessing
python data_preprocessing.py

# Download PDB structure files (optional)
python pdb_downloader.py
```

### Model Training

```bash
# Start training
python main.py
```


## 🎯 Supported Datasets

- **Davis**: Kinase inhibitor dataset
- **KIBA**: Kinase-inhibitor bioactivity data
- **PDBBind**: Protein-ligand complex structure data

