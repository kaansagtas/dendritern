"""Verify all downloaded full-text references and generate MANIFEST.json."""

import json
from pathlib import Path
from pypdf import PdfReader

ROOT = Path(r"c:\dev\ai-model\references_fulltext")

REFERENCES = [
    # 23 arXiv existing refs
    {"citekey": "vaswani2017attention", "file": "vaswani2017attention.pdf", "group": "existing", "year": 2017, "venue": "NeurIPS", "url": "https://arxiv.org/abs/1706.03762", "title": "Attention Is All You Need"},
    {"citekey": "ma2024era1bit", "file": "ma2024era1bit.pdf", "group": "existing", "year": 2024, "venue": "arXiv", "url": "https://arxiv.org/abs/2402.17764", "title": "The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits"},
    {"citekey": "wang2025bitnetv2", "file": "wang2025bitnetv2.pdf", "group": "existing", "year": 2025, "venue": "arXiv", "url": "https://arxiv.org/abs/2504.18415", "title": "BitNet v2: Native 4-bit Activations with Hadamard Transformation for 1-bit LLMs"},
    {"citekey": "gemma2026gemma4", "file": "gemma2026gemma4.pdf", "group": "existing", "year": 2026, "venue": "arXiv", "url": "https://arxiv.org/abs/2607.02770", "title": "Gemma 4 Technical Report"},
    {"citekey": "deepseek2026v41", "file": "deepseek2026v41.pdf", "group": "existing", "year": 2026, "venue": "arXiv", "url": "https://arxiv.org/abs/2609.19969", "title": "DeepSeek-V4.1-Flash Technical Report"},
    {"citekey": "deepseek2025mhc", "file": "deepseek2025mhc.pdf", "group": "existing", "year": 2025, "venue": "arXiv", "url": "https://arxiv.org/abs/2512.24880", "title": "Manifold-Constrained Hyper-Connections"},
    {"citekey": "deepseek2024v3", "file": "deepseek2024v3.pdf", "group": "existing", "year": 2024, "venue": "arXiv", "url": "https://arxiv.org/abs/2412.19437", "title": "DeepSeek-V3 Technical Report"},
    {"citekey": "behrouz2025titans", "file": "behrouz2025titans.pdf", "group": "existing", "year": 2025, "venue": "arXiv", "url": "https://arxiv.org/abs/2501.00663", "title": "Titans: Learning to Memorize at Test Time"},
    {"citekey": "bae2025mor", "file": "bae2025mor.pdf", "group": "existing", "year": 2025, "venue": "arXiv", "url": "https://arxiv.org/abs/2507.10524", "title": "Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation"},
    {"citekey": "wei2026diminishing", "file": "wei2026diminishing.pdf", "group": "existing", "year": 2026, "venue": "arXiv", "url": "https://arxiv.org/abs/2603.23701", "title": "The Diminishing Returns of Early-Exit Decoding in Modern LLMs"},
    {"citekey": "liu2025larosa", "file": "liu2025larosa.pdf", "group": "existing", "year": 2025, "venue": "arXiv", "url": "https://arxiv.org/abs/2507.01299", "title": "LaRoSA: Enhancing LLM Efficiency via Layerwise Rotated Sparse Activation"},
    {"citekey": "zhang2024relu2", "file": "zhang2024relu2.pdf", "group": "existing", "year": 2024, "venue": "arXiv", "url": "https://arxiv.org/abs/2402.03804", "title": "ReLU^2 Wins: Discovering Efficient Activation Functions for Sparse LLMs"},
    {"citekey": "graves2016act", "file": "graves2016act.pdf", "group": "existing", "year": 2016, "venue": "arXiv", "url": "https://arxiv.org/abs/1603.08983", "title": "Adaptive Computation Time for Recurrent Neural Networks"},
    {"citekey": "banino2021pondernet", "file": "banino2021pondernet.pdf", "group": "existing", "year": 2021, "venue": "arXiv", "url": "https://arxiv.org/abs/2107.05407", "title": "PonderNet: Learning to Ponder"},
    {"citekey": "ashkboos2024quarot", "file": "ashkboos2024quarot.pdf", "group": "existing", "year": 2024, "venue": "arXiv", "url": "https://arxiv.org/abs/2404.00456", "title": "QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs"},
    {"citekey": "liu2024spinquant", "file": "liu2024spinquant.pdf", "group": "existing", "year": 2024, "venue": "arXiv", "url": "https://arxiv.org/abs/2405.16406", "title": "SpinQuant: LLM Quantization with Learned Rotations"},
    {"citekey": "penedo2024fineweb", "file": "penedo2024fineweb.pdf", "group": "existing", "year": 2024, "venue": "arXiv", "url": "https://arxiv.org/abs/2406.17557", "title": "The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale"},
    {"citekey": "masry2022chartqa", "file": "masry2022chartqa.pdf", "group": "existing", "year": 2022, "venue": "ACL Findings", "url": "https://arxiv.org/abs/2203.10244", "title": "ChartQA: A Benchmark for Question Answering about Charts with Visual and Logical Reasoning"},
    {"citekey": "cobbe2021gsm8k", "file": "cobbe2021gsm8k.pdf", "group": "existing", "year": 2021, "venue": "arXiv", "url": "https://arxiv.org/abs/2110.14168", "title": "Training Verifiers to Solve Math Word Problems"},
    {"citekey": "shazeer2020glu", "file": "shazeer2020glu.pdf", "group": "existing", "year": 2020, "venue": "arXiv", "url": "https://arxiv.org/abs/2002.05202", "title": "GLU Variants Improve Transformer"},
    {"citekey": "zhang2019rmsnorm", "file": "zhang2019rmsnorm.pdf", "group": "existing", "year": 2019, "venue": "NeurIPS", "url": "https://arxiv.org/abs/1910.07467", "title": "Root Mean Square Layer Normalization"},
    {"citekey": "su2024roformer", "file": "su2024roformer.pdf", "group": "existing", "year": 2024, "venue": "Neurocomputing", "url": "https://arxiv.org/abs/2104.09864", "title": "RoFormer: Enhanced Transformer with Rotary Position Embedding"},
    {"citekey": "beltagy2020longformer", "file": "beltagy2020longformer.pdf", "group": "existing", "year": 2020, "venue": "arXiv", "url": "https://arxiv.org/abs/2004.05150", "title": "Longformer: The Long-Document Transformer"},
    # 3 open web/technical docs
    {"citekey": "radford2019gpt2", "file": "radford2019gpt2.pdf", "group": "existing", "year": 2019, "venue": "OpenAI", "url": "https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf", "title": "Language Models are Unsupervised Multitask Learners"},
    {"citekey": "prismml2026bonsai", "file": "prismml2026bonsai.md", "group": "existing", "year": 2026, "venue": "HuggingFace", "url": "https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "title": "Ternary-Bonsai-2.5-27B: Extreme Ternary Compression with Blockwise Hadamard Rotation"},
    {"citekey": "jordan2024muon", "file": "jordan2024muon.txt", "group": "existing", "year": 2024, "venue": "Blog", "url": "https://kellerjordan.github.io/posts/muon/", "title": "Muon: An Optimizer for Hidden Layers in Neural Networks"},
    # 4 paywalled/classic journal & conf papers
    {"citekey": "mountcastle1997columnar", "file": "mountcastle1997columnar.pdf", "group": "existing", "year": 1997, "venue": "Brain", "url": "https://doi.org/10.1093/brain/120.4.701", "title": "The Columnar Organization of the Neocortex"},
    {"citekey": "rao1999predictive", "file": "rao1999predictive.pdf", "group": "existing", "year": 1999, "venue": "Nature Neuroscience", "url": "https://doi.org/10.1038/4580", "title": "Predictive Coding in the Visual Cortex: A Functional Interpretation of Some Extra-Classical Receptive-Field Effects"},
    {"citekey": "sinkhorn1964relationship", "file": "sinkhorn1964relationship.pdf", "group": "existing", "year": 1964, "venue": "Annals of Mathematical Statistics", "url": "https://doi.org/10.1214/aoms/1177703591", "title": "A Relationship Between Arbitrary Positive Matrices and Doubly Stochastic Matrices"},
    {"citekey": "tillet2019triton", "file": "tillet2019triton.pdf", "group": "existing", "year": 2019, "venue": "ACM MAPL", "url": "https://doi.org/10.1145/3315508.3329973", "title": "Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations"},
    # 7 new 2024-2026 Neurocomputing papers
    {"citekey": "neuro_w4416040605_tempogpt", "file": "neuro_w4416040605_tempogpt.pdf", "group": "new_neurocomputing", "year": 2025, "venue": "Neurocomputing", "url": "https://doi.org/10.1016/j.neucom.2025.132035", "title": "TempoGPT: Enhancing time series reasoning in multi-modal language model via quantizing embedding"},
    {"citekey": "neuro_w4410431342_vit_edge", "file": "neuro_w4410431342_vit_edge.pdf", "group": "new_neurocomputing", "year": 2025, "venue": "Neurocomputing", "url": "https://doi.org/10.1016/j.neucom.2025.130417", "title": "Vision transformers on the edge: A comprehensive survey of model compression and acceleration strategies"},
    {"citekey": "neuro_w4401561314_stcsnn", "file": "neuro_w4401561314_stcsnn.pdf", "group": "new_neurocomputing", "year": 2024, "venue": "Neurocomputing", "url": "https://doi.org/10.1016/j.neucom.2024.128364", "title": "STCSNN: High energy efficiency spike-train level spiking neural networks with spatio-temporal conversion"},
    {"citekey": "neuro_w4415254796_mksgn", "file": "neuro_w4415254796_mksgn.pdf", "group": "new_neurocomputing", "year": 2025, "venue": "Neurocomputing", "url": "https://doi.org/10.1016/j.neucom.2025.131796", "title": "MK-SGN: A spiking graph convolutional network with multimodal fusion and knowledge distillation for skeleton-based action recognition"},
    {"citekey": "neuro_w4412025918_brain_hci", "file": "neuro_w4412025918_brain_hci.pdf", "group": "new_neurocomputing", "year": 2025, "venue": "Neurocomputing", "url": "https://doi.org/10.1016/j.neucom.2025.130928", "title": "Brain-inspired computing based on deep learning for human-computer interaction: A review"},
    {"citekey": "neuro_w4413453955_hcattention", "file": "neuro_w4413453955_hcattention.pdf", "group": "new_neurocomputing", "year": 2026, "venue": "Neurocomputing", "url": "https://doi.org/10.1016/j.neucom.2026.134247", "title": "HCAttention: Extreme KV cache compression via heterogeneous attention computing for LLMs"},
    {"citekey": "neuro_w4411196468_shared_attn", "file": "neuro_w4411196468_shared_attn.pdf", "group": "new_neurocomputing", "year": 2025, "venue": "Neurocomputing", "url": "https://doi.org/10.1016/j.neucom.2025.130587", "title": "Beyond KV caching: Shared attention for efficient LLMs"},
]

manifest = []
ok_count = 0
missing = []

for ref in REFERENCES:
    fpath = ROOT / ref["file"]
    entry = dict(ref)
    if not fpath.exists() or fpath.stat().st_size == 0:
        entry.update({"status": "paywalled_or_unavailable", "pages": 0, "size_kb": 0.0})
        missing.append(entry)
    elif fpath.suffix.lower() == ".pdf":
        try:
            raw_head = fpath.open("rb").read(5)
            if raw_head != b"%PDF-":
                raise ValueError("Not a PDF header")
            reader = PdfReader(str(fpath))
            pages = len(reader.pages)
            sample_text = "".join((reader.pages[i].extract_text() or "") for i in range(min(3, pages)))
            if pages < 1 or len(sample_text.strip()) < 200:
                raise ValueError("Insufficient extractable text")
            entry.update({"status": "downloaded", "pages": pages, "size_kb": round(fpath.stat().st_size / 1024, 1)})
            ok_count += 1
        except Exception as e:
            fpath.unlink(missing_ok=True)
            entry.update({"status": "paywalled_or_unavailable", "pages": 0, "size_kb": 0.0, "reason": str(e)})
            missing.append(entry)
    else:
        txt = fpath.read_text(encoding="utf-8", errors="ignore")
        if len(txt.strip()) >= 500:
            entry.update({"status": "downloaded", "pages": 1, "size_kb": round(fpath.stat().st_size / 1024, 1)})
            ok_count += 1
        else:
            fpath.unlink(missing_ok=True)
            entry.update({"status": "paywalled_or_unavailable", "pages": 0, "size_kb": 0.0})
            missing.append(entry)
    manifest.append(entry)

(ROOT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"VERIFIED: {ok_count}/{len(REFERENCES)} downloaded; {len(missing)} paywalled/unavailable:")
for m in missing:
    print(f"  - {m['citekey']} | {m['venue']} ({m['year']}) | {m['url']} -> {m['file']}")
