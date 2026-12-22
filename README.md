# STRAP project website

The STRAP project website — a static single-page site, no build step.
Layout inspired by the [ImageNet `neurips-blog` site](https://github.com/klarajanouskova/ImageNet/tree/neurips-blog).

## Paper — coming soon

**SEAR-VLM: Semantic Embedding for Any Region Learned with Structured MLLM Annotations**
Klara Janouskova\*, Zuzana Moravcikova\*, Nikita Kisel, Jiri Matas — Visual Recognition Group, CTU in Prague (\*equal contribution)

> We introduce **SEAR-VLM**, which turns a pretrained vision–language model (VLM) into a region
> encoder by conditioning its pooling head on the query region. Each image is encoded once, after
> which the supplied boxes or masks restrict pooling attention over its cached patch tokens to
> produce embeddings in the pretrained image–text space.
>
> To supply its supervision, we introduce the **STRAP** (STructured Region Annotations single Pass)
> dataset. A single pass of an open-weight multimodal LLM (MLLM) returns a machine-readable record
> that jointly localizes and describes the objects in each image, avoiding multi-stage annotation
> pipelines. We annotate 2M web images with no human labels.
>
> When finetuning only the pooling head, **SEAR-SigLIP2** improves over the frozen SigLIP2 readout
> on five fine-grained benchmarks by 15.6 percentage points on average, and by 11.8 percentage
> points on seven open-vocabulary region-recognition benchmarks. We also apply SEAR-VLM to DINOv3
> and CLIP, outperforming all prior CLIP-based baselines.

The preprint will be posted on arXiv soon and linked from the site once it is public.

## Structure

- `index.html` — the project page (nav, hero, abstract, pipeline, schema, examples, data, citation)
- `examples.html` — self-contained annotation-examples browser
- `src/styles.css` — base stylesheet from the reference site (fixed VRG muted palette) + STRAP-specific additions at the end
- `src/main.js` — dark-mode toggle + BibTeX copy
- `assets/images/` — favicon and figures
- `.nojekyll` — tells GitHub Pages to serve the files as-is

## Local preview

In VSCode: **Run Task** (`Cmd+Shift+P` → "Tasks: Run Task", or `Cmd+Shift+B` for the default) and pick one of the tasks in `.vscode/tasks.json`:

- **Show STRAP website (serve + open browser)** — default build task; starts the server and opens the page
- **Serve STRAP website (localhost:8000)** — server only

Stop either one by killing its terminal. Or from a terminal:

```sh
python3 -m http.server 8000
# open http://localhost:8000
```

## Before deploying — open TODOs

Search `index.html` for `TODO`:

- [x] Annotation pipeline figure — lives at `assets/images/annot_pipeline.png`, shown in the above-the-fold teaser (source: `annot_pipeline.pdf` in the AAAI paper repo)
- [x] Author list, affiliations, point-of-contact email
- [x] Venue badge (AAAI 2027)
- [ ] Paper (arXiv) links — nav, hero, footer (currently disabled)
- [ ] Dataset (Hugging Face) links — nav, hero, data section, footer (currently disabled)
- [x] Code repository links
- [x] Paper title + abstract (SEAR-VLM) shown in the "Paper &amp; Citation" section
- [ ] Real BibTeX entry (placeholder uses the SEAR-VLM title; needs the arXiv id/eprint fields)
- [ ] Illustrative JSON record in the Schema section — align field names with the released schema

## Deploying

GitHub Pages serves this branch at https://klarajanouskova.github.io/STRAP/ (Settings → Pages →
"Deploy from a branch" → `website`, `/ (root)`). Every push to `website` redeploys the site. The
dataset code is on the `main` branch.

## License

The **website in this repository** — HTML, CSS, JS and the accompanying text — is released under the
MIT License (see [`LICENSE`](LICENSE)).

The wider STRAP release is licensed as stated on the site:

- Annotations — records, annotation prompt, JSON schema: **CC BY 4.0**
- Annotation-pipeline code: **MIT**
- Source images are not redistributed; they stay under the terms of CC3M and DataComp-1B

```
MIT License

Copyright (c) 2026 Klara Janouskova, Zuzana Moravcikova, Nikita Kisel, Jiri Matas
Visual Recognition Group, Czech Technical University in Prague

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
