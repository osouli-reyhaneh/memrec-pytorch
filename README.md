# MemRec: Collaborative Memory-Augmented Agentic Recommender System<br/>
<br/>
PyTorch implementation of MemRec, a collaborative memory-augmented agentic recommender system. This repository contains the project's memory graph, recommendation engine, and training and evaluation pipeline.<br/>
<br/>
Paper: https://aclanthology.org/2026.acl-long.2061/<br/>
DOI: 10.18653/v1/2026.acl-long.2061<br/>
<br/>
Repository contents:<br/>
memrec_project/<br/>
|-- .gitignore<br/>
|-- requirements.txt<br/>
`-- src/<br/>
    |-- memory_graph.py<br/>
    |-- memrec_engine.py<br/>
    `-- train_eval.py<br/>
<br/>
Requirements:<br/>
- Python 3.11<br/>
- PyTorch >= 2.0.0<br/>
- pandas >= 2.0.0<br/>
- scikit-learn >= 1.3.0<br/>
- networkx >= 3.0<br/>
- tqdm >= 4.65.0<br/>
- transformers >= 4.30.0<br/>
<br/>
Setup:<br/>
python -m venv venv<br/>
.\venv\Scripts\Activate.ps1<br/>
python -m pip install --upgrade pip<br/>
pip install -r requirements.txt<br/>
<br/>
Run:<br/>
python src/train_eval.py<br/>
<br/>
Evaluation results (MovieLens: 313 users, 1,515 items, 31,643 interactions):<br/>
Epoch 01 | Loss: 0.6750 | Hit@10: 0.2360 | NDCG@10: 0.1212<br/>
Epoch 02 | Loss: 0.6010 | Hit@10: 0.2760 | NDCG@10: 0.1420<br/>
Epoch 03 | Loss: 0.5581 | Hit@10: 0.2640 | NDCG@10: 0.1406<br/>
Epoch 04 | Loss: 0.5383 | Hit@10: 0.2880 | NDCG@10: 0.1404<br/>
Epoch 05 | Loss: 0.5253 | Hit@10: 0.3040 | NDCG@10: 0.1484<br/>
<br/>
Citation:<br/>
<br/>
@inproceedings{chen2026memrec,<br/>
  title     = {MemRec: Collaborative Memory-Augmented Agentic Recommender System},<br/>
  author    = {Chen, Weixin and Zhao, Yuhan and Huang, Jingyuan and Ye, Zihe and Ju, Mingxuan and Zhao, Tong and Shah, Neil and Chen, Li and Zhang, Yongfeng},<br/>
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},<br/>
  year      = {2026},<br/>
  doi       = {10.18653/v1/2026.acl-long.2061},<br/>
  url       = {https://aclanthology.org/2026.acl-long.2061/}<br/>
}<br/>

Author:<br/>
Reyhaneh Osouli<br/>
PhD Student in Software Engineering<br/>
GitHub: https://github.com/osouli-reyhaneh<br/>
