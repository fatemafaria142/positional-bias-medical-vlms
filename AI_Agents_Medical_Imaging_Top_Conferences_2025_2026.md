# AI Agents for Medical Imaging at A* Conferences (2025 and 2026)

Searched on 28 December 2026.

## Summary

| Conference | 2025 | 2026 | Total |
|---|---|---|---|
| NeurIPS | 4 | 8 | 12 |
| ICML | 1 | 4 | 5 |
| ICLR | 1 | 4 | 5 |
| CVPR | 0 | 4 | 4 |
| ICCV | 2 | Not held | 2 |
| ECCV | Not held | 3 | 3 |
| AAAI | 0 | 5 | 5 |
| IJCAI | 0 | 2 | 2 |
| ACL | 1 | 3 | 4 |
| EMNLP | 3 | 7 | 10 |
| KDD | 0 | 0 | 0 |
| ACM MM | 1 | 2 | 3 |
| WWW | 0 | 0 | 0 |
| **Total** | **13** | **42** | **55** |

| Topic | 2025 | 2026 | Total |
|---|---|---|---|
| Radiology | 2 | 10 | 12 |
| Pathology | 3 | 7 | 10 |
| Surgery and medical video | 1 | 3 | 4 |
| Medical VQA and diagnosis | 6 | 11 | 17 |
| Segmentation and image processing | 1 | 6 | 7 |
| Software, tools and research workflows | 0 | 5 | 5 |

## 2026

### Radiology

| Paper | Conference | First author | What it does |
|---|---|---|---|
| [PASS: Probabilistic Agentic Supernet Sampling for Interpretable and Adaptive Chest X-Ray Reasoning](https://doi.org/10.1609/aaai.v40i36.40328) | AAAI 2026 | Yushi Feng | Chooses which chest X-ray tools to run at each step and gives a probability for each choice. |
| [LungNoduleAgent: A Collaborative Multi-Agent System for Precision Diagnosis of Lung Nodules](https://doi.org/10.1609/aaai.v40i35.40225) | AAAI 2026 | Cheng Yang | Agents find lung nodules in CT, describe them and grade malignancy. |
| [GEMA-Score: Granular Explainable Multi-Agent Scoring Framework for Radiology Report Evaluation](https://doi.org/10.1609/aaai.v40i15.38302) | AAAI 2026 | Zhenxuan Zhang | Agents score the quality of radiology reports and explain the score. |
| [MARCH: Multi-Agent Radiology Clinical Hierarchy for CT Report Generation](https://aclanthology.org/2026.acl-short.24/) | ACL 2026 | Yi Lin | Agents copy a radiology team hierarchy to write and check CT reports. |
| [OralGPT-Plus: Learning to Use Visual Tools via Reinforcement Learning for Panoramic X-ray Analysis](https://cvpr.thecvf.com/virtual/2026/poster/40162) | CVPR 2026 | Yuxuan Fan | Agentic model that re-inspects regions of panoramic dental X-rays. |
| [How Well Can Modern LLMs Act as Agent Cores in Radiology Environments?](https://aclanthology.org/2026.emnlp-main.1000/) | EMNLP 2026 | Qiaoyu Zheng | RadA-BenchPlat: tests LLM agents in radiology; the best agents fall to 0.327 on long tasks. |
| [ACTOR: Agentic CT Reasoning with Radiologist-Aligned Actions](https://aclanthology.org/2026.emnlp-main.2402/) | EMNLP 2026 | Xingyu Qian | Agent reads CT by scrolling, zooming, changing windows and measuring, like a radiologist. |
| [RouteVerify: A Diagnostic Study of Tool-Augmented Chest X-ray Agents](https://aclanthology.org/2026.findings-emnlp.813/) | EMNLP 2026 (Findings) | Haochen Liu | Studies why chest X-ray agents with tools fail; they stay slightly below a direct vision-language model. |
| [LUMINA: LongitUdinal MultImodal reasoNing Agent for Medical Imaging](https://aclanthology.org/2026.emnlp-main.1753/) | EMNLP 2026 | Zhaoqi An | Agent compares a patient's visits over time, for example to predict Alzheimer's progression. |
| [3DMedAgent: Unified Perception-to-Understanding for 3D Medical Analysis](https://openreview.net/forum?id=TH6pLxCOQ3) | ICML 2026 | Ziyue Wang | Lets 2D multimodal LLMs analyse 3D CT by using tools, with no 3D training. |

### Pathology

| Paper | Conference | First author | What it does |
|---|---|---|---|
| [Toward Interpretable Analysis of Whole-slide Pathology Images via Large Language Model-based Agentic Reasoning](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/3339.pdf) | ECCV 2026 | Jingyun Chen | PathAgent: LLM agent explores slides step by step and records its evidence, with no training. |
| [Patho-AgenticRAG: Towards Multimodal Agentic Retrieval-Augmented Generation for Pathology VLMs via Reinforcement Learning](https://doi.org/10.1609/aaai.v40i35.40239) | AAAI 2026 | Wenchuan Zhang | Agent searches pathology textbook pages by text and image to reduce hallucinations. |
| [SurvAgent: Hierarchical CoT-Enhanced Case Banking and Dichotomy-Based Multi-Agent System for Multimodal Survival Prediction](https://doi.org/10.1145/3767308.3835399) | ACM MM 2026 | Guolin Huang | Agents combine pathology slides and gene data to predict cancer survival. |
| [MedInsightBench: Evaluating Medical Analytics Agents Through Multi-Step Insight Discovery in Multi-modal Medical Data](https://aclanthology.org/2026.emnlp-main.1272/) | EMNLP 2026 | Zhenghao Zhu | 332 cancer cases that test whether agents can find insights in pathology data. |
| [SP-Mind: An Autonomous Reasoning Agent for Spatial Proteomics Analysis](https://openreview.net/forum?id=UJcB3XrffF) | ICML 2026 | YuCheng Yuan | Agent that runs the full analysis of spatial proteomics tissue images. |
| [SAGE: Evidence-First Biomarker Discovery through Multi-Agent Reasoning](https://openreview.net/forum?id=7S3W9FIQbm) | NeurIPS 2026 | Sahar Almahfouz Nasser | Agents propose, debate and test new image biomarkers in pathology. |
| [PathNavigate: A Training-Free Pathology Agent with Surprise-Guided Scan and Shared Slide Memory for Whole-Slide VQA](https://openreview.net/forum?id=FIFc5S0Khq) | NeurIPS 2026 | Chunze Yang | Agent finds the key regions in a slide to answer questions, with no training. |

### Surgery and medical video

| Paper | Conference | First author | What it does |
|---|---|---|---|
| [Surgical AI Copilot: Energy-Based Fourier Gradient Low-Rank Adaptation for Surgical LLM Agent Reasoning and Planning](https://doi.org/10.1609/aaai.v40i3.37164) | AAAI 2026 | Jiayuan Huang | LLM agent for pituitary surgery that plans tasks such as MRI tumour segmentation and instrument tracking. |
| [MedScope: Incentivizing "Think with Videos" for Clinical Reasoning via Coarse-to-Fine Tool Calling](https://openreview.net/forum?id=OOyPj8hdiM) | ICML 2026 | Wenjie Li | Model calls tools to find and check evidence in long clinical videos. |
| [How to Train a Surgeon? Benchmarking Generalist Agents in Surgical Scene Understanding](https://openreview.net/forum?id=mUEEwbzwMy) | NeurIPS 2026 | Gengyuan Zhang | Benchmark and training environment for general agents that interpret surgical scenes. |

### Medical VQA and diagnosis

| Paper | Conference | First author | What it does |
|---|---|---|---|
| [MMedAgent-RL: Optimizing Multi-Agent Collaboration for Multimodal Medical Reasoning](https://openreview.net/forum?id=2awntLXwR6) | ICLR 2026 | Peng Xia | Trains GP agents with reinforcement learning to work with specialist agents on medical image questions. |
| [CARE: Towards Clinical Accountability in Multi-Modal Medical Reasoning with an Evidence-Grounded Agentic Framework](https://openreview.net/forum?id=whRAOJiyHM) | ICLR 2026 | Yuexi Du | Coordinator agent uses segmented regions as evidence before answering. |
| [MedAgent-Pro: Towards Evidence-based Multi-modal Medical Diagnosis via Reasoning Agentic Workflow](https://openreview.net/forum?id=ZOuU0udyA4) | ICLR 2026 | Ziyue Wang | Agent plans the diagnosis from medical guidelines, then uses visual tools on each patient. |
| [MedVR: Annotation-Free Medical Visual Reasoning via Agentic Reinforcement Learning](https://openreview.net/forum?id=cK35kNVm5r) | ICLR 2026 | Zheng Jiang | Agentic reinforcement learning that teaches models to reason from the image, with no step labels. |
| [Dialectic-Med: Mitigating Diagnostic Hallucinations via Counterfactual Adversarial Multi-Agent Debate](https://aclanthology.org/2026.findings-acl.1837/) | ACL 2026 (Findings) | Zhixiang Lu | Agents argue for and against a diagnosis using visual evidence, to reduce hallucinations. |
| [MedSPA: Self-planning Medical Agents](https://aclanthology.org/2026.emnlp-main.1368/) | EMNLP 2026 | Luu Van Huy | One agent plans what to inspect and a second writes the final answer. |
| [ActiveMedAgent: Cost-Aware Trajectory Learning for Multimodal Medical Diagnosis](https://aclanthology.org/2026.findings-emnlp.1434/) | EMNLP 2026 (Findings) | Weiwei Ma | Learns when another test or image is worth its cost before making a diagnosis. |
| [ArogyaSutra: A Multi-Agent Framework for Multimodal Medical Reasoning in Indic Languages](https://doi.org/10.24963/ijcai.2026/799) | IJCAI 2026 | Tanmoy Kanti Halder | Agents answer medical image questions in English and seven Indian languages. |
| [Learning When to Collaborate: Selective Multi-Agent Medical Reasoning via Uncertainty-Aware Routing](https://openreview.net/forum?id=zf8s1ZPTZE) | NeurIPS 2026 | Jiacheng Hou | SMART-Med: calls extra agents only when the first agent is unsure. |
| [Selective Answering for Medical VQA via Parallel Independent Claim Verification](https://openreview.net/forum?id=jPgQvPpJTX) | NeurIPS 2026 | Donghee Han | PICV: checks each visual claim separately and declines to answer when the image does not support one. |
| [Med-Agentic: Distilling Agentic Medical Reasoning with Internalized Meta-Capabilities](https://openreview.net/forum?id=OddJPCN8CO) | NeurIPS 2026 | Yucheng Zhou | Trains agent-style reasoning steps into one model, so no external tools are called. |

### Segmentation and image processing

| Paper | Conference | First author | What it does |
|---|---|---|---|
| [IBISAgent: Reinforcing Pixel-Level Visual Reasoning in MLLMs for Universal Biomedical Object Referring and Segmentation](https://cvpr.thecvf.com/virtual/2026/poster/39581) | CVPR 2026 | Yankai Jiang | Agent segments by clicking and refining the mask over several steps. |
| [Ophiuchus: Incentivizing Tool-augmented "Think with Images" for Joint Medical Segmentation, Understanding and Reasoning](https://openreview.net/forum?id=coJqVkqb03) | ICML 2026 | Yankai Jiang | Model decides when and where to use tools for segmentation and diagnosis. |
| [LLM-Orchestrated Diagnose–Plan–Treat for Mixed-Degradation CT Reconstruction](https://doi.org/10.24963/ijcai.2026/17) | IJCAI 2026 | Yongqiang Huang | AgenticCT: LLM agents plan the order of steps that repair degraded CT images. |
| [Search2Adapt: Multi-Agent Collaborative Tree Search for Source-Free Unsupervised Domain Adaptation](https://doi.org/10.1145/3767308.3835160) | ACM MM 2026 | Yulong Shi | Four agents search for the best way to adapt segmentation to new medical data. |
| [Structure and Semantic-Guided Closed-Loop Medical Image Anomaly Detection via Multi-Agent Collaboration](https://openreview.net/forum?id=LplVYRTK4x) | NeurIPS 2026 | Chunjing Xiao | S2Agent: agents repeatedly refine a normal-looking reference image to detect anomalies. |
| [CANDICE: Agentic Causal Disentanglement with Class Conditional Knowledge Integration for Long Tailed Domain Generalization](https://aclanthology.org/2026.findings-acl.2018/) | ACL 2026 (Findings) | Midhat Urooj | Agentic framework for rare classes and new hospitals, tested on 10 medical imaging datasets. |

### Software, tools and research workflows

| Paper | Conference | First author | What it does |
|---|---|---|---|
| [MedOpenClaw and MedFlowBench: Auditing Medical Agents in Full-Study Workflows](https://openreview.net/forum?id=LoRV8GArdJ) | NeurIPS 2026 | Weixiang Shen | Tests agents that operate 3D Slicer and QuPath on full studies. |
| [CarePilot: A Multi-Agent Framework for Long-Horizon Computer Task Automation in Healthcare](https://arxiv.org/abs/2603.24157) | CVPR 2026 (Findings) | Akash Ghosh | Agents complete long tasks in medical software, including DICOM viewers and annotation tools. |
| [Simple Agents Outperform Experts in Biomedical Imaging Workflow Optimization](https://cvpr.thecvf.com/virtual/2026/poster/39154) | CVPR 2026 | Xuefei Wang | Simple coding agents adapt biomedical imaging pipelines better than human experts. |
| [TopoAgent: An Agentic Framework for Automated Topology Learning in Medical Imaging](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/8755.pdf) | ECCV 2026 | Guangyu Meng | Agent picks the best topology features for each medical image dataset, using 21 tools. |
| [VERITAS: A Multi-agent Co-scientist for Verifiable Image-Derived Hypothesis Testing](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/10931.pdf) | ECCV 2026 | Lucas Stoffl | Agents test research hypotheses directly on cardiac and brain MRI data. |

## 2025

### Radiology

| Paper | Conference | First author | What it does |
|---|---|---|---|
| [MedRAX: Medical Reasoning Agent for Chest X-ray](https://openreview.net/forum?id=JiFfij5iv0) | ICML 2025 | Adibvafa Fallahpour | Agent that joins chest X-ray tools with a multimodal LLM, plus ChestAgentBench, a test of 2,500 questions. |
| [RadGPT: Constructing 3D Image-Text Tumor Datasets](https://iccv.thecvf.com/virtual/2025/poster/2471) | ICCV 2025 | Pedro Bassi | Vision-language agent that segments tumours in CT and writes the report. |

### Pathology

| Paper | Conference | First author | What it does |
|---|---|---|---|
| [PathFinder: A Multi-Modal Multi-Agent System for Medical Diagnostic Decision-Making Applied to Histopathology](https://iccv.thecvf.com/virtual/2025/poster/1318) | ICCV 2025 | Fatemeh Ghezloo | Four agents triage, navigate, describe and diagnose whole slide images. |
| [PathGen-1.6M: 1.6 Million Pathology Image-text Pairs Generation through Multi-agent Collaboration](https://openreview.net/forum?id=rFpZnn11gj) | ICLR 2025 | Yuxuan Sun | Several agent models work together to build 1.6 million pathology image-text pairs. |
| [CPathAgent: An Agent-based Foundation Model for Interpretable High-Resolution Pathology Image Analysis Mimicking Pathologists' Diagnostic Logic](https://openreview.net/forum?id=XKVhXWkPbp) | NeurIPS 2025 | Yuxuan Sun | Agent that zooms and moves around a slide as a pathologist does. |

### Surgery and medical video

| Paper | Conference | First author | What it does |
|---|---|---|---|
| [Multi-scale Temporal Prediction via Incremental Generation and Multi-agent Collaboration](https://openreview.net/forum?id=wTBhWbCRpN) | NeurIPS 2025 | Zhitao Zeng | Agents work together to predict what happens next in surgical and general scenes. |

### Medical VQA and diagnosis

| Paper | Conference | First author | What it does |
|---|---|---|---|
| [MedAgentBoard: Benchmarking Multi-Agent Collaboration with Conventional Methods for Diverse Medical Tasks](https://openreview.net/forum?id=BPpG4qQaNj) | NeurIPS 2025 | Yinghao Zhu | Benchmark showing that multi-agent systems do not always beat single LLMs or conventional methods. |
| [MTBBench: A Multimodal Sequential Clinical Decision-Making Benchmark in Oncology](https://openreview.net/forum?id=anzoPBV4jI) | NeurIPS 2025 | Kiril Vasilev | Agent benchmark that copies tumour board decisions, using multimodal patient data over time. |
| [MAM: Modular Multi-Agent Framework for Multi-Modal Medical Diagnosis via Role-Specialized Collaboration](https://aclanthology.org/2025.findings-acl.1298/) | ACL 2025 (Findings) | Yucheng Zhou | LLM agents act as GP, specialists, radiologist, assistant and director to reach a diagnosis. |
| [Med-VRAgent: A Framework for Medical Visual Reasoning-Enhanced Agents](https://aclanthology.org/2025.emnlp-main.939/) | EMNLP 2025 | Guangfu Guo | Agent that uses visual guidance and tree search to improve medical visual reasoning. |
| [AMANDA: Agentic Medical Knowledge Augmentation for Data-Efficient Medical Visual Question Answering](https://aclanthology.org/2025.findings-emnlp.1350/) | EMNLP 2025 (Findings) | Ziqing Wang | Agents add medical knowledge to help answer image questions, with no training. |
| [3MDBench: Medical Multimodal Multi-agent Dialogue Benchmark](https://aclanthology.org/2025.emnlp-main.1353/) | EMNLP 2025 | Ivan Sviridov | Simulated patient and assessor agents test vision-language models in online consultations with images. |

### Segmentation and image processing

| Paper | Conference | First author | What it does |
|---|---|---|---|
| [MARL-MambaContour: Unleashing Multi-Agent Deep Reinforcement Learning for Active Contour Optimization in Medical Image Segmentation](https://doi.org/10.1145/3746027.3755147) | ACM MM 2025 | Ruicheng Zhang | Each contour point is a reinforcement learning agent that moves to fit the organ boundary (not LLM-based). |

## Related papers

These are not counted above. They are workshop papers, or medical imaging is only a small part of the work.

| Paper | Conference | First author | What it does |
|---|---|---|---|
| [Tool Quality, Not Framework Complexity: Evaluating RLM Vision, Code, and Memory Pipelines for Radiology Applications](https://aclanthology.org/2026.realm-1.26/) | EMNLP 2026 (workshop) | Jonas Schewior | Workshop paper. Finds that direct vision beats agent pipelines on 100 chest X-rays. |
| [V-RAM: A Visual Retrieval-Augmented Multi-Agent Reasoning Framework for Medical Dialogue Diagnosis](https://aclanthology.org/2026.realm-1.41/) | EMNLP 2026 (workshop) | Shukraditya Bose | Workshop paper. Agents retrieve similar images during a diagnostic conversation. |
| [Role-Diverse Agent Forests for Neuroimaging Triage: When Does Prompt-Induced Role Diversity Help?](https://aclanthology.org/2026.realm-1.60/) | EMNLP 2026 (workshop) | Tamara Kostova | Workshop paper. Four agents with different roles do not reliably beat one agent on brain scans. |
| [LungCURE: Benchmarking Multimodal Real-World Clinical Reasoning for Precision Lung Cancer Diagnosis and Treatment](https://doi.org/10.1145/3767308.3838653) | ACM MM 2026 | Fangyu Hao | Lung cancer benchmark and a multi-agent framework; the focus is clinical decisions more than images. |
| [MediSketch: Test-Time Scaling for Multimodal Patient Education](https://aclanthology.org/2026.findings-emnlp.2280/) | EMNLP 2026 (Findings) | Zhipeng Tang | Agent makes a picture and a simple explanation of radiology findings for patients. |
| [HypoExplore: Agentic Discovery with Active Hypothesis Exploration](https://aclanthology.org/2026.findings-emnlp.2285/) | EMNLP 2026 (Findings) | Jaywon Koo | General research agent, tested partly on two medical imaging tasks. |
| [BioXArena: Benchmarking LLM Agents on Multi-Modal Biomedical Machine Learning Tasks](https://openreview.net/forum?id=uFVrUm3zfO) | NeurIPS 2026 | Loka Li | Tests coding agents on 76 biomedical tasks; imaging is one of nine areas. |
| [Diversity Over Frequency: Rethinking Tool Use in Visual Chain-of-Thought Agents](https://openreview.net/forum?id=taH7v2Qy8M) | ICML 2026 | Dong-Hee Kim | Studies how visual agents use tools; medical image questions are one of the tests. |
| [Concept-RuleNet: Grounded Multi-Agent Neurosymbolic Reasoning in Vision Language Models](https://doi.org/10.1609/aaai.v40i35.40212) | AAAI 2026 | Sanchit Sinha | General multi-agent reasoning, tested on two medical imaging tasks. |
| [4KAgent: Agentic Any Image to 4K Super-Resolution](https://openreview.net/forum?id=IKxKs3rF9V) | NeurIPS 2025 | Yushen Zuo | General image enhancement agent, also tested on X-ray, ultrasound and eye images. |
| [SonoGym: High Performance Simulation for Challenging Surgical Tasks with Robotic Ultrasound](https://openreview.net/forum?id=SRStCEJ0Qu) | NeurIPS 2025 | Yunke Ao | Simulator for training robot ultrasound agents with reinforcement learning (not LLM-based). |
