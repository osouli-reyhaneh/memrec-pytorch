# MemRec: Collaborative Memory-Augmented Agentic Recommender System

PyTorch implementation of MemRec, a collaborative memory-augmented agentic recommender system. This repository contains the project's memory graph, recommendation engine, and training and evaluation pipeline.

Paper: https://aclanthology.org/2026.acl-long.2061/
DOI: 10.18653/v1/2026.acl-long.2061

Repository contents:
memrec_project/
|-- .gitignore
|-- requirements.txt
`-- src/
    |-- memory_graph.py
    |-- memrec_engine.py
    `-- train_eval.py

Requirements:
- Python 3.11
- PyTorch >= 2.0.0
- pandas >= 2.0.0
- scikit-learn >= 1.3.0
- networkx >= 3.0
- tqdm >= 4.65.0
- transformers >= 4.30.0

Setup:
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

Run:
python src/train_eval.py

Evaluation results (MovieLens: 313 users, 1,515 items, 31,643 interactions):
Epoch 01 | Loss: 0.6750 | Hit@10: 0.2360 | NDCG@10: 0.1212
Epoch 02 | Loss: 0.6010 | Hit@10: 0.2760 | NDCG@10: 0.1420
Epoch 03 | Loss: 0.5581 | Hit@10: 0.2640 | NDCG@10: 0.1406
Epoch 04 | Loss: 0.5383 | Hit@10: 0.2880 | NDCG@10: 0.1404
Epoch 05 | Loss: 0.5253 | Hit@10: 0.3040 | NDCG@10: 0.1484

Citation:

@inproceedings{chen2026memrec,<br/>
  title     = {MemRec: Collaborative Memory-Augmented Agentic Recommender System},
  author    = {Chen, Weixin and Zhao, Yuhan and Huang, Jingyuan and Ye, Zihe and Ju, Mingxuan and Zhao, Tong and Shah, Neil and Chen, Li and Zhang, Yongfeng},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year      = {2026},
  doi       = {10.18653/v1/2026.acl-long.2061},
  url       = {https://aclanthology.org/2026.acl-long.2061/}
}

Author:
Reyhaneh Osouli
PhD Student in Software Engineering
GitHub: https://github.com/osouli-reyhaneh
