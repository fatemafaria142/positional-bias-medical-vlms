# Agentic AI for Medical Image Registration

21 papers from 2025 and 2026, found as of 28 December 2026. Descriptions are based mostly on the abstracts. † means the abstract was not available, so the description comes from the title.

| Group | Papers |
|---|---|
| LLM agent controls the registration | 3 |
| LLM agent uses registration as one step | 9 |
| Multimodal LLM checks the registration | 1 |
| Text or language models inside the registration (no agent) | 8 |

**Rank** is the CORE conference rank (ICORE2026). CORE does not rank journals, preprints or workshops.

## Papers in journals and ranked conferences

| Where | Papers |
|---|---|
| NeurIPS (conference, A*) | 1 |
| MICCAI (conference, A) | 1 |
| IEEE Trans. Medical Imaging (journal) | 1 |
| IEEE Trans. Neural Networks and Learning Systems (journal) | 1 |
| Int. J. Computer Assisted Radiology and Surgery (journal) | 1 |
| Computer Science and Application (journal, in Chinese) | 1 |
| Int. J. Radiation Oncology Biology Physics (journal, meeting abstract) | 1 |
| Neuro-Oncology (journal, meeting abstract) | 1 |

## LLM agent controls the registration

The closest matches to the topic. None is in a top journal or a full A*/A/B conference paper yet.

| Paper | Where | Type and rank | First author | What the agent does |
|---|---|---|---|---|
| [ACCREDIT: A Quality-Aware Agentic Engine for Cell-resolved Cross-modal Image Registration with Dynamic Iterative Tuning](https://doi.org/10.64898/2026.08.08.743602) | bioRxiv, 2026 | Preprint | Le Zhou | Aligns tissue images from different sources to H&E slides. Each result gets a quality score. If the score is poor, an LLM agent finds the cause and picks a fix. |
| [Language-Guided Agentic AI Framework for Image Registration in Prostate SBRT Using Model Context Protocol](https://doi.org/10.1016/j.ijrobp.2026.06.1862) | Int. J. Radiation Oncology Biology Physics, 2026 | Journal, meeting abstract | Anran Zhao | The clinician types an instruction, and the LLM agent picks the CT-MR registration tool. Tested on 4 patients. |
| [Research on Multi-Strategy Optimization Method Library and LLM Dynamic Scheduling for Medical Image Registration](https://doi.org/10.12677/csa.2026.165159) | Computer Science and Application, 2026 | Journal, in Chinese | Zewei Zhong | An LLM chooses which of 8 optimizers to run for CT-MRI affine registration. Similarity rose about 0.7% over the best fixed method, on 14 samples. |

## LLM agent uses registration as one step

| Paper | Where | Type and rank | First author | Role of registration |
|---|---|---|---|---|
| [MedOpenClaw and MedFlowBench: Auditing Medical Agents in Full-Study Workflows](https://arxiv.org/abs/2603.24649) | NeurIPS, 2026 | Conference, A* | Weixiang Shen | Agents operate 3D Slicer, including registering follow-up brain MRI to the first scan. The authors report that multi-step registration workflows remain unreliable. |
| [Local LLMs as cooperative agents for low-cost surgical navigation support (NOVA)](https://doi.org/10.1007/s11548-026-03772-3) | Int. J. Computer Assisted Radiology and Surgery, 2026 | Journal | C. Barr | Voice-style commands to LLM agents run patient registration (patient to scan, not image to image) in a neuronavigation system. 81% of commands succeeded. |
| [Agentic AI-assisted development of an end-to-end automated MRI processing pipeline for glioma patients](https://doi.org/10.1093/neuonc/noag245.174) | Neuro-Oncology, 2026 | Journal, meeting abstract | M. Slachta | A neurosurgeon used an LLM coding agent to build an MRI pipeline that includes rigid registration. It ran on 700 MRI exams. |
| [Agentic Large Language Models for Training-Free Neuro-Radiological Image Analysis](https://arxiv.org/abs/2604.16729) | MICCAI workshop, 2026 | Workshop | Ayhan Can Erdur | Calls ANTsPy to align brain scans to each other and to an atlas before tumor segmentation. |
| [NeuroAgent: LLM Agents for Multimodal Neuroimaging Analysis and Research](https://arxiv.org/abs/2605.06584) | arXiv, 2026 | Preprint | Lujia Zhong | Runs ANTs and Elastix, and retries with new settings if registration fails. |
| [Towards a Virtual Neuroscientist: Autonomous Neuroimaging Analysis via Multi-Agent Collaboration (NEXUS)](https://arxiv.org/abs/2605.09366) | arXiv, 2026 | Preprint | Keqi Han | Several agents write brain MRI pipelines that include registration, and check their quality. |
| [NeuroPilot: An Agent-Driven Smart Pipeline for Processing, Quality Control, and Managing Neuroimages](https://arxiv.org/abs/2608.07541) | arXiv, 2026 | Preprint | Yiyao Chen | Picks the right brain MRI pipeline, checks registration quality, and tries to fix failed cases. |
| [One-for-All Adaptive Radiotherapy Planning Agent](https://arxiv.org/abs/2607.14870) | arXiv, 2026 | Preprint | Shaoyan Pan | Aligns earlier MRI or PET-CT to the daily CBCT, then outlines organs and plans the dose. |
| [dMRI-Agent: An LLM-Driven Intelligent Agent for Automating Computational Diffusion MRI Workflows](https://arxiv.org/abs/2612.22002) | arXiv, 2026 | Preprint | Wei Zhang | Automates diffusion MRI processing, including registration, inside 3D Slicer. |

## Multimodal LLM checks the registration

| Paper | Where | Type and rank | First author | What it does |
|---|---|---|---|---|
| [Medical Image Alignment Assessment as a Test of Generalist Visual Reasoning in Frontier Multimodal Models](https://arxiv.org/abs/2610.06896) | arXiv, 2026 | Preprint | Ross Callaghan | Asks multimodal LLMs whether two brain scans (MRI-PET, T1w-FLAIR) are aligned. GPT-6 was over 85% correct in almost all tests. Earlier models were sometimes barely above chance. |

## Text or language models inside the registration (no agent)

| Paper | Where | Type and rank | First author | What it does |
|---|---|---|---|---|
| [CIM-VTP: Correlation-Guided Image Modeling With Visual-Textual Task Prompt for Universal Medical Image Registration](https://doi.org/10.1109/tmi.2026.3690772) | IEEE Trans. Medical Imaging, 2026 | Journal | Housheng Xie | One model for six registration tasks. Visual and text prompts tell it which kind of task it is doing. |
| [Spatially Covariant Image Registration With Text Prompts (textSCF)](https://doi.org/10.1109/tnnls.2024.3454076) | IEEE Trans. Neural Networks and Learning Systems, 2025 | Journal | Xiang Chen | Uses text descriptions of organs from a vision-language model. Tested on brain MRI and abdomen CT. |
| [KGT-Reg: Knowledge-Guided Multimodal Framework for Medical Image Registration](https://papers.miccai.org/miccai-2026/0529-Paper2403.html) | MICCAI, 2026 | Conference, A | Yuhe Dai | Adds organ text descriptions and an anatomy knowledge graph to a registration network. Tested on brain MRI and abdomen CT. |
| [TA-MIR: Text Aggregation for Multimodal Feature Representation in Medical Image Registration](https://doi.org/10.1109/isbi60581.2025.10981063) | ISBI, 2025 | Conference, not in CORE | Yuhe Dai | Adds anatomical text to a U-Net registration network. |
| [FCReg: Medical Image Registration Network with Image-Text Feature Coupling](https://doi.org/10.1007/978-981-95-5631-1_27) | PRCV, 2026 | Conference, not in CORE | Yijie He | Combines image and text features for registration. † |
| [Text Conditioned Implicit Visual Chain-of-Reasoning for Unsupervised 3D Medical Image Registration](https://doi.org/10.1007/978-3-032-31673-8_42) | Pattern Recognition (Springer LNCS), 2026 | Conference, rank not checked | Muhammad Zafar Iqbal | Expert text guides a coarse-to-fine 3D deformable registration. |
| [FoundationMorph: a 3D vision-language foundation model for unsupervised medical image registration](https://doi.org/10.1117/12.3047509) | SPIE Medical Imaging, 2025 | Conference, rank not checked | Shaoyan Pan | A 3D vision-language model for registration. Tested on brain MRI and lung 4D-CT. |
| [Personalising Deformable Image Registration with Clinical Context and Deformation History for Adaptive Radiotherapy (CAP-DIR)](https://arxiv.org/abs/2610.18926) | arXiv, 2026 | Preprint | Caiwen Jiang | Uses clinical text, dose, contours and earlier registrations. Evaluated on 16,361 CT exams. |
