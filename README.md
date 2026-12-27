Set-Content -Path README.md -Encoding utf8 -Value @'
# MemRec: Collaborative Memory-Augmented Agentic Recommender System

PyTorch implementation of **MemRec**, a collaborative memory-augmented agentic recommender system. This repository contains the project’s memory graph, recommendation engine, and training and evaluation pipeline.

Paper: [MemRec: Collaborative Memory-Augmented Agentic Recommender System](https://aclanthology.org/2026.acl-long.2061/)  
DOI: [10.18653/v1/2026.acl-long.2061](https://doi.org/10.18653/v1/2026.acl-long.2061)

## Repository contents
```text
memrec_project/
├── .gitignore
├── requirements.txt
└── src/
├── memory_graph.py
├── memrec_engine.py
└── train_eval.py

Requirements
Python 3.11
Dependencies listed in requirements.txt
Setup
Run these commands from the repository directory in PowerShell:


content_copy
powershell

note_add
ویرایش با Canvas
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Run

content_copy
powershell

note_add
ویرایش با Canvas
python src/train_eval.py
Evaluation results
The reported run used a MovieLens data slice with 313 users, 1,515 items, and 31,643 interactions.


content_copy
Epoch	Loss	Hit@10	NDCG@10
1	0.6750	0.2360	0.1212
2	0.6010	0.2760	0.1420
3	0.5581	0.2640	0.1406
4	0.5383	0.2880	0.1404
5	0.5253	0.3040	0.1484
These values are from the recorded local run; results can vary with data, configuration, and random seed.

Citation

content_copy
bibtex

note_add
ویرایش با Canvas
@inproceedings{chen2026memrec,
  title     = {MemRec: Collaborative Memory-Augmented Agentic Recommender System},
  author    = {Chen, Weixin and Zhao, Yuhan and Huang, Jingyuan and Ye, Zihe and Ju, Mingxuan and Zhao, Tong and Shah, Neil and Chen, Li and Zhang, Yongfeng},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year      = {2026},
  doi       = {10.18653/v1/2026.acl-long.2061},
  url       = {https://aclanthology.org/2026.acl-long.2061/}
}
Author
Reyhaneh Osouli
PhD Student in Software Engineering
GitHub: @osouli-reyhaneh '@

git add README.md git commit -m “docs: add MemRec project README” git push
