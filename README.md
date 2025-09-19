# DrugDL: Dual-modal deep learning framework for multi-property drug prediction and targeted therapy discovery

## 🎯 Overview

DrugDL is an advanced deep learning framework designed for comprehensive drug molecule representation and multi-task prediction in drug discovery. It addresses key challenges such as limited generalizability of single-modal representations, the lack of multitask prediction frameworks, and weak adaptability in cold-start scenarios.

![DrugDL](images/drugdl.jpg)

*Figure : DrugDL Framework Architecture*
## ✨ Key Features

- **🧬 Multi-Modal Representation Learning**: Integrates chemical and biological spaces for enhanced feature extraction
- **📊 Multi-Task Prediction**: Simultaneously predicts multiple drug properties and interactions
- **🔄 Cross-Modal Contrastive Learning**: Captures intricate drug-target interaction mechanisms
- **❄️ Cold-Start Adaptability**: Robust performance in scenarios with limited data
- **🚀 End-to-End Pipeline**: From data preprocessing to prediction and analysis

## 📁 Datasets

The framework utilizes the following datasets:

| Dataset | Description | Size | Source |
|---------|-------------|------|--------|
| **🧬 C.csv** | Carcinogenicity data | ~3,000 molecules | CPDB, CCRIS, ISSCAN |
| **💊 DILI.csv** | Drug-induced liver injury data | ~10,000 drugs | LTKB, LiverTox, Hepatox |
| **🔗 DTI.csv** | Drug-target interactions | ~80,000 interactions | BindingDB, BioSNAP, Human |
| **⚠️ hERG.csv** | hERG toxicity data | 20,000 molecules | ChEMBL, PubChem, BindingDB |
| **🧫 M.csv** | Mutagenicity data | ~30,000 molecules | CPDB, CCRIS, ISSCAN |

## 🗂️ Project Structure

| File | Description                                            |
|------|--------------------------------------------------------|
| `📄 dataset.py` | Data ingestion, cleaning, and feature initialization   |
| `📊 Data.py` | Data loading and batching for deep learning frameworks |
| `🔍 Substructure_Extraction.py` | Extracts pharmacophore motifs from drug molecules      |
| `🕸️ graph_structure_tool.py` | Constructs atom and motif graphs for feature learning  |
| `🤖 model.py` | Implements DrugDL's core architecture                  |
| `🎯 main.py` | Main entry point for training and evaluation           |
| `🔗 predictor.py` | A hybrid framework for downstream task prediction      |


## ⚙️ Installation

You can quickly start this code journey by executing the following command.
### 1. Create a Python 3.8 environment
```bash
conda create -n drugdl python=3.8
conda activate drugdl
```
### 2. Install core dependencies
```bash
pip install torch==1.11.0+cu113 
pip install RDKit==2024.03.5
pip install numpy==1.24.3
pip install pandas==2.5.0
```
### 3. Run main.py to start
```bash
python main.py
```

### 4. Run predictor.py to predict downstream tasks
```bash
python predictor.py
```
## 🔄 System requirements 
+ Operating System: ubuntu20.04
+ CPU: 16 vCPU Intel(R) Xeon(R) Gold 6430
+ GPU: RTX 4090(24GB) * 1
+ CUDA: 11.3

## 📄 Tutorials
Tutorials can be found in Tutorials_DrugDL.pdf.

## 📧 Contact
If you have any questions about the code or the paper, you can contact me.
**📨 Email:** qiz991003@163.com

