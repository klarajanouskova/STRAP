# STRAP

**STructured Region Annotations single Pass**

[Paper](https://arxiv.org/abs/2612.35003) ·
[Project page](https://klarajanouskova.github.io/STRAP/) ·
[Dataset on Hugging Face](https://huggingface.co/datasets/vrg-prague/STRAP)

STRAP provides structured region annotations for 2,000,000 web images: 1M from
CC3M and 1M from DataComp-1B, 10.35M objects in total. Each object has a
bounding box, a basic-level label with a naming hierarchy, a short description,
attributes, parts, and the categories it could be mistaken for. Objects
reference each other by ID in interactions and occlusion relations. The
multimodal LLM Qwen3.6-35B-A3B generated all annotations for an image in one
structured pass.

This repository holds the code around the dataset. The annotations themselves
are on Hugging Face.

| directory | contents |
|---|---|
| [`data/`](data/) | Download and load the dataset, parse records, turn them into region/text training pairs, and fetch the images. Start here to **use** STRAP. |
| [`annotation/`](annotation/) | The prompt, the JSON schema, and the annotation pipeline: a vLLM server for the model (one 40 GB A100 is enough), clients, filtering, and conversion to the released format. Start here to **reproduce or extend** the annotation. |

Each directory has its own README and requirements.

## Citation

If you use STRAP, please cite the paper:

```bibtex
@article{janouskova2026searvlm,
  title         = {{SEAR-VLM}: Semantic Embedding for Any Region Learned with Structured {MLLM} Annotations},
  author        = {Janouskova, Klara and Moravcikova, Zuzana and Kisel, Nikita and Matas, Jiri},
  journal       = {arXiv preprint arXiv:2612.35003},
  eprint        = {2612.35003},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  year          = {2026}
}
```

## License

The code in this repository is released under the [Apache License 2.0](LICENSE).
The annotations are released separately on
[Hugging Face](https://huggingface.co/datasets/vrg-prague/STRAP) under CC BY 4.0.

The two patches in [annotation/server/patches/](annotation/server/patches/) are
third-party code, also under Apache 2.0; see the
[credits](annotation/server/README.md#why-plain-int4marlin).
