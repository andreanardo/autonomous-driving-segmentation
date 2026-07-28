# Comprehensive Road Scene Understanding for Autonomous Driving

This repository contains the official PyTorch implementation for our project on semantic segmentation and anomaly detection in urban driving environments. 

Most existing autonomous driving approaches operate under a closed-set assumption, struggling when unexpected objects appear. In this project, we investigate the **Evidential Open-world Mask Transformer (EoMT)** for joint semantic segmentation and anomaly detection, comparing it against a pixel-based **ERFNet** baseline.

## 🚀 Key Contributions
* **Cross-Dataset Taxonomy Alignment**: We implement a dense remapping tensor to adapt a 133-class COCO-pretrained model to the 19-class Cityscapes taxonomy for zero-shot evaluation.
* **Parameter-Efficient Fine-Tuning**: We utilize **Layer-wise Learning Rate Decay (LLRD)** to adapt the EoMT model to Cityscapes. This keeps the entire model trainable and computationally efficient without introducing additional parameters like LoRA. 
* **Robust Anomaly Scoring**: We investigate multiple post-hoc anomaly scoring methods applied directly to the model's outputs: Maximum Softmax Probability (MSP), MaxLogit, MaxEntropy, and **Rejected by All (RbA)**. 

## 📊 Datasets
The models are evaluated on the following benchmarks:
* **Semantic Segmentation**: Cityscapes dataset (19 target categories).
* **Anomaly Detection (Out-of-Distribution)**: 
  * SegmentMeIfYouCan (SMIYC) - RoadAnomaly and RoadObstacle tracks.
  * Fishyscapes - Lost and Found and Static subsets.

## 🏆 Main Results

### Semantic Segmentation (Cityscapes Validation Set)
Our fine-tuned EoMT model significantly reconstructs missing taxonomic concepts, surpassing the baseline for morphologically complex classes like trains and trucks.
* **ERFNet (Pixel Baseline)**: 72.2% mIoU.
* **EoMT Fine-Tuned (Ours via LLRD $\gamma=0.6$)**: 79.8% mIoU.

### Anomaly Segmentation
* **SMIYC RO-21**: Our fine-tuned model using the **RbA** scoring method reaches **94.00 AuPRC** and **0.43 FPR95**.
* **Fishyscapes Static**: The fine-tuned model reaches **85.18 AuPRC** and **5.50 FPR95** with RbA.
* **Stability**: **MaxEntropy** emerges as the most stable and reliable scoring method across all evaluated checkpoints, as it considers the full probability distribution. *Note: Calibration techniques like Temperature Scaling showed a negligible impact on MSP performance.*

## 🛠️ Project Structure
```text
├── data/                  # Cityscapes, SMIYC, and Fishyscapes datasets
├── models/                # EoMT and ERFNet architecture definitions
├── weights/               # Pre-trained COCO weights and fine-tuned Cityscapes checkpoints
├── notebooks/             # Data exploration and qualitative results generation
├── train.py               # LLRD fine-tuning script
├── evaluate.py            # Zero-shot and fine-tuned evaluation script
├── utils_anomaly.py       # Post-hoc scoring methods (MaxEntropy, RbA, etc.)
└── requirements.txt       # Environment dependencies
