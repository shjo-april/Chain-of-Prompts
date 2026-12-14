<div align="center">

<a href="https://accv2026.org/conference-program/#oral-8"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/chip-oral-dark.png"><img src="assets/readme/chip-oral.png" width="115" alt="ACCV 2026 Oral"></picture></a>&emsp;<a href="https://accv2026.org/wp-content/uploads/2026/12/accv2026_program.pdf#page=6" title="36 oral presentations from 1,308 submissions (2.75%)"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/chip-top-dark.png"><img src="assets/readme/chip-top.png" width="229" alt="Top 2% (36 of 1,308 submissions)"></picture></a>&emsp;<a href="https://asci.artificialintelligencepathology.org/#asci-spotlights" title="NeurIPS 2026 Workshop ASCI, Spotlight: one of 10 spotlight talks (non-archival)"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/chip-spotlight-dark.png"><img src="assets/readme/chip-spotlight.png" width="350" alt="NeurIPS 2026 Workshop ASCI Spotlight (Top-10)"></picture></a>

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/title-dark.png"><img src="assets/readme/title.png" width="440" alt="Chain-of-Prompts"></picture>

### One&nbsp;Click&nbsp;per&nbsp;Cell&nbsp;Type&nbsp;Suffices: Training-free&nbsp;Group&nbsp;Interaction for&nbsp;Cell&nbsp;Instance&nbsp;Segmentation

[Sanghyun&nbsp;Jo](https://shjo-april.github.io/)<sup>1,2</sup>, [Seo&nbsp;Jin&nbsp;Lee](https://scholar.google.com/citations?user=DeXBsToAAAAJ&hl=en)<sup>1</sup>, [Seohyung&nbsp;Hong](https://seohyunghong.github.io/)<sup>1</sup>, [Yoorim&nbsp;Gang](https://scholar.google.com/citations?user=DkFZubgAAAAJ&hl=en)<sup>1</sup>, [Hyeongsub&nbsp;Kim](https://sites.google.com/view/hyeongsub/)<sup>1,3</sup>, [Hyungseok&nbsp;Seo](https://cgt.snu.ac.kr/principal-investigator)<sup>1,†</sup>, [Kyungsu&nbsp;Kim](https://aibl.snu.ac.kr/pi-information)<sup>1,†</sup>

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/orgs-dark.png"><img src="assets/readme/orgs.png" width="344" alt="1 Seoul National University, 2 OGQ, 3 LG CNS"></picture>&ensp;<a href="https://aibl.snu.ac.kr" title="SNU AIBL: Artificial Intelligence &amp; Biomedicine Lab"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/aibl-dark.png"><img src="assets/readme/aibl.png" width="59" alt="AIBL, Seoul National University"></picture></a>

<b>† Corresponding Authors</b>&ensp;[h.seo@snu.ac.kr](mailto:h.seo@snu.ac.kr) · [kyskim@snu.ac.kr](mailto:kyskim@snu.ac.kr)

**[Project&nbsp;Page](https://shjo-april.github.io/Chain-of-Prompts/)** · **[Paper](https://openaccess.thecvf.com/content/ACCV2026/papers/Jo_One_Click_per_Cell_Type_Suffices_Training-free_Group_Interaction_for_ACCV_2026_paper.pdf)** · [CVF](https://openaccess.thecvf.com/content/ACCV2026/html/Jo_One_Click_per_Cell_Type_Suffices_Training-free_Group_Interaction_for_ACCV_2026_paper.html) · [arXiv](https://arxiv.org/abs/2605.29429) · [Poster](https://shjo-april.github.io/Chain-of-Prompts/static/data/Poster.pdf) · [Slides&nbsp;(PDF)](https://shjo-april.github.io/Chain-of-Prompts/static/ACCV2026_CoP_Oral_Public.pdf) · [PPTX](https://shjo-april.github.io/Chain-of-Prompts/static/ACCV2026_CoP_Oral_Public.pptx) · [Video&nbsp;Demo](#video) · [Code&nbsp;&amp;&nbsp;Data](#code)

</div>

## <a name="demo"></a>From 245 Clicks to 3

Click **one cell per type**. CoP finds similar cells using the frozen encoder of [µSAM or SAM3](#results). The demo uses SAM3.

<picture><source media="(max-width: 600px)" srcset="assets/readme/demo-mobile.webp"><img src="assets/readme/demo.webp" width="100%" alt="CoNSeP test_2. SAM3 with 245 clicks, one per cell, scores 0.499 AJI. SAM3 with the same 3 clicks scores 0.009 AJI. SAM3 + CoP with those 3 clicks scores 0.451 AJI."></picture>

### How Many Clicks Does SAM3 Need?

Three clicks give SAM3 three masks. CoP adds **205 automatic prompts** and returns **191 masks** from those same clicks. With [all 245 clicks](https://shjo-april.github.io/Chain-of-Prompts/static/ACCV2026_CoP_Oral_Public.pdf#page=4), SAM3 returns 196 masks.

SAM3 first reaches CoP's score at the **212-click** checkpoint in this recording (AJI was measured every 4 clicks). CoP retains **90.4%** of the AJI from clicking every cell.

<picture><source media="(max-width: 600px)" srcset="assets/readme/demo-chart-mobile.webp"><img src="assets/readme/demo-chart.webp" width="600" alt="SAM3 AJI by click count, rising from 0.009 at 3 clicks to 0.499 at 245 clicks. The dashed line marks CoP's 0.451 AJI from 3 clicks."></picture>

<sub>The Aggregated Jaccard Index (AJI) measures how well individual masks match the annotations. Higher is better. Both figures show [recorded predictions](#reproducing-the-hero-gif); the [project page](https://shjo-april.github.io/Chain-of-Prompts/#demo) replays them and lets you change the number of SAM3 clicks.</sub>

**[97.6% Fewer User Clicks Across 11 Benchmarks](#results)**

## <a name="method"></a><a name="-how-it-works"></a>How One Click Finds More Cells

The frozen image encoder runs once. Each click gives CoP an example of the cell type to find. CoP then repeats two operations, **finding reliable matches** and **choosing where to search next**. All model weights stay frozen. [Full Method Figure](assets/method_overview.png)

### Which Points Look Like the Clicked Cell?

**Hierarchical Similarity Gating (HSG)** combines fine features that locate cells with coarse features that distinguish their types.

<picture><source media="(max-width: 600px)" srcset="assets/readme/hsg-mobile.webp"><img src="assets/readme/hsg.webp" width="525" alt="Fine Detail, Cell-Type Cues and Gated Matches: sharp local responses, broader patches, and the sparse responses that remain after gating."></picture>

CoP multiplies the two similarity maps and keeps responses above the mean plus one standard deviation. Each connected region contributes a candidate point at its similarity-weighted center.

### Where Should the Next Prompt Go?

**Farthest Prompt Recursion (FPR)** selects the candidate farthest from its nearest previous prompt, then searches again from that point.

<picture><source media="(max-width: 600px)" srcset="assets/readme/fpr-mobile.webp"><img src="assets/readme/fpr.webp" width="525" alt="First Search, Next Search and After Recursion: the points spread from the clicked cell to the rest of the tissue."></picture>

The star marks the user's click. Diamonds mark new prompts. The search stops when no new points appear or the step limit is reached. The model's decoder turns each point into a mask.

### Why Can a Click Represent a Cell Type?

Before a user clicks, same-type cells already cluster in SAM's low-resolution features. The colors below identify annotated cell types in the same tissue image.

<a href="assets/umap.png"><picture><source media="(max-width: 600px)" srcset="assets/readme/umap-mobile.webp"><img src="assets/readme/umap.webp" width="100%" alt="UMAP of cell features. The three colors overlap at high resolution and form distinct clusters at low resolution."></picture></a>

### One Scale vs. Two Scales

Combining both scales raises AJI from the stronger single-scale score of **0.545 to 0.731**.

| Feature Scales & Threshold | AJI ↑ |
|:--|:-:|
| Low Resolution Only | 0.419 |
| High Resolution Only | 0.545 |
| Both · Mean Only | 0.641 |
| **Both · Mean + Std. Dev.** | **0.731** |

### One Search vs. Recursion

Recursion raises AJI from **0.482 to 0.731**. Selecting the farthest point also beats the closest and midpoint rules.

| Prompt Selection | AJI ↑ |
|:--|:-:|
| No Recursion | 0.482 |
| Closest | 0.612 |
| Midpoint | 0.658 |
| **Farthest** | **0.731** |

<sub>CoNIC · Frozen SAM3 · Paper Table 4 & Section 4.3. Both tests report AJI. Each changes one part of CoP while keeping the other fixed.</sub>

## <a name="livecell"></a>One Click in a Phase-Contrast Image

LIVECell has no cell-type labels. A **single click per image** starts the search, even without an H&E stain.

<picture><source media="(max-width: 600px)" srcset="assets/readme/livecell-mobile.webp"><img src="assets/readme/livecell.webp" width="100%" alt="LIVECell SKOV3, 87 annotated cells. SAM3 with 87 clicks scores 0.748 AJI. SAM3 with 1 click scores 0.004 AJI. SAM3 + CoP with 1 click scores 0.699 AJI."></picture>

<sub>SAM3 first reaches the one-click CoP score at 82 clicks. Across ten starting points, CoP scores range from 0.441 to 0.717 AJI on this image.</sub>

## <a name="results"></a><a name="-results"></a>Model-Agnostic Prompting with µSAM & SAM3

**[Paper Tables 1-3](https://openaccess.thecvf.com/content/ACCV2026/papers/Jo_One_Click_per_Cell_Type_Suffices_Training-free_Group_Interaction_for_ACCV_2026_paper.pdf#page=9)**

### <a name="all-benchmarks"></a>97.6% Fewer User Clicks

We applied the same CoP strategy to both models without retraining. Across 11 benchmarks (9,702 images), mean clicks per image fell from 118.1 to 2.78.

µSAM retains **85.9% to 99.6%** of its baseline AJI with CoP, and SAM3 retains **91.2% to 99.8%**.

<sub>For both models, CoP uses one click per cell type. Without type labels, it uses one click per image.</sub>

<picture><source media="(max-width: 600px)" srcset="assets/readme/click-plot-mobile.webp"><img src="assets/readme/click-plot.webp" width="389" alt="Mean human clicks per image on a log scale. Per-cell prompting averages between 24.5 and 626.9 clicks per image. Adding CoP reduces the range to 1 through 3.88 clicks."></picture>

<table>
<thead><tr><th align="left">Dataset</th><th>Click Reduction</th><th>µSAM AJI Retained</th><th>SAM3 AJI Retained</th></tr></thead>
<tbody>
<tr><th colspan="4" align="left">H&amp;E · One Click per Type</th></tr>
<tr><td>CoNIC</td><td align="center">114.4 → 3.88 (<b>96.6%</b>)</td><td align="center">0.759 → 0.652 (<b>85.9%</b>)</td><td align="center">0.801 → 0.731 (<b>91.3%</b>)</td></tr>
<tr><td>CoNSeP</td><td align="center">626.9 → 3.86 (<b>99.4%</b>)</td><td align="center">0.785 → 0.712 (<b>90.7%</b>)</td><td align="center">0.716 → 0.653 (<b>91.2%</b>)</td></tr>
<tr><td>PanNuke</td><td align="center">24.5 → 2.05 (<b>91.6%</b>)</td><td align="center">0.789 → 0.734 (<b>93.0%</b>)</td><td align="center">0.830 → 0.782 (<b>94.2%</b>)</td></tr>
<tr><th colspan="4" align="left">H&amp;E · One Click per Image</th></tr>
<tr><td>MoNuSeg</td><td align="center">478.4 → 1.0 (<b>99.8%</b>)</td><td align="center">0.837 → 0.834 (<b>99.6%</b>)</td><td align="center">0.802 → 0.795 (<b>99.1%</b>)</td></tr>
<tr><td>TNBC</td><td align="center">67.2 → 1.0 (<b>98.5%</b>)</td><td align="center">0.866 → 0.862 (<b>99.5%</b>)</td><td align="center">0.860 → 0.858 (<b>99.8%</b>)</td></tr>
<tr><td>CryoNuSeg</td><td align="center">242.4 → 1.0 (<b>99.6%</b>)</td><td align="center">0.795 → 0.790 (<b>99.4%</b>)</td><td align="center">0.786 → 0.773 (<b>98.3%</b>)</td></tr>
<tr><td>CPM-17</td><td align="center">118.9 → 1.0 (<b>99.2%</b>)</td><td align="center">0.850 → 0.840 (<b>98.8%</b>)</td><td align="center">0.851 → 0.846 (<b>99.4%</b>)</td></tr>
<tr><th colspan="4" align="left">Non-H&amp;E · One Click per Image</th></tr>
<tr><td>CellBinDB</td><td align="center">80.5 → 1.0 (<b>98.8%</b>)</td><td align="center">0.770 → 0.758 (<b>98.4%</b>)</td><td align="center">0.831 → 0.817 (<b>98.3%</b>)</td></tr>
<tr><td>Cellpose</td><td align="center">105.9 → 1.0 (<b>99.1%</b>)</td><td align="center">0.653 → 0.628 (<b>96.2%</b>)</td><td align="center">0.819 → 0.800 (<b>97.7%</b>)</td></tr>
<tr><td>Kromp</td><td align="center">137.5 → 1.0 (<b>99.3%</b>)</td><td align="center">0.855 → 0.837 (<b>97.9%</b>)</td><td align="center">0.888 → 0.880 (<b>99.1%</b>)</td></tr>
<tr><td>LIVECell</td><td align="center">297.6 → 1.0 (<b>99.7%</b>)</td><td align="center">0.570 → 0.546 (<b>95.8%</b>)</td><td align="center">0.704 → 0.671 (<b>95.3%</b>)</td></tr>
</tbody>
</table>

<sub>Baseline → + CoP · Mean Human Clicks per Image & AJI. Each model's baseline uses one click per cell. AJI retained is the score with CoP divided by that baseline score. Human click counts exclude automatic prompts (Supplementary Table S1).</sub>

<details>
<summary><b>Paper Tables 1-3</b> · All baselines, with AJI and Dice</summary>
<br>

Prompts: text (𝒯), visual (𝒱), unsupervised (✗), mask supervision (ℳ), per-instance points (𝒫<sub>N</sub>) and per-type points (𝒫<sub>T</sub>).

**H&E with cell-type labels** · CoNIC, CoNSeP and PanNuke

<img src="assets/table_typed.png" width="100%" alt="Paper table: H&amp;E benchmarks with cell-type labels">

**H&E without cell-type labels** · MoNuSeg, TNBC, CryoNuSeg and CPM-17

<img src="assets/table_he_untyped.png" width="100%" alt="Paper table: H&amp;E benchmarks without cell-type labels">

**Non-H&E without cell-type labels** · CellBinDB, Cellpose, Kromp and LIVECell

<img src="assets/table_non-he_untyped.png" width="100%" alt="Paper table: non-H&amp;E benchmarks without cell-type labels">

</details>

### What Did the Paper Measure on the Same Image?

Both runs use **3 instead of 245 clicks** on one CoNSeP image, a **98.8% reduction**. The paper and the recorded demo use different runs. The table above reports dataset averages. [Paper Figure 2](https://openaccess.thecvf.com/content/ACCV2026/papers/Jo_One_Click_per_Cell_Type_Suffices_Training-free_Group_Interaction_for_ACCV_2026_paper.pdf#page=3)

<a href="assets/figure2.png"><img src="assets/figure2.png" width="100%" alt="Figure 2. Manual prompting fills the image one cell at a time. Group prompting reaches 0.589 AJI after three clicks."></a>

| CoNSeP test_2 | SAM3 · 245 Clicks | SAM3 +&nbsp;CoP · 3 Clicks | AJI Retained |
|:--|:-:|:-:|:-:|
| Paper · Figure 2 | 0.627 | 0.589 | **93.9%** |
| [Recorded Demo](#demo) | 0.499 | 0.451 | **90.4%** |

### How Does Staining Affect Transfer?

On unstained LIVECell images, the H&E-trained CellViT scores **0.041**. SAM3 + CoP scores **0.671** from one click per image.

<picture><source media="(max-width: 600px)" srcset="assets/readme/staining-mobile.webp"><img src="assets/readme/staining.webp" width="366" alt="The same non-H&amp;E region in the ground truth, CellViT and SAM3 + CoP. CellViT misses the cells in the highlighted area."></picture>

<table>
<thead>
<tr><th rowspan="2" align="left">Dataset</th><th colspan="2">Supervised AJI</th><th colspan="3">+ CoP</th></tr>
<tr><th>CellViT</th><th>Cellpose3</th><th>Clicks</th><th>µSAM AJI</th><th>SAM3 AJI</th></tr>
</thead>
<tbody>
<tr><th colspan="6" align="left">H&amp;E · One Click per Type</th></tr>
<tr><td>CoNIC</td><td align="center">0.371</td><td align="center">0.173</td><td align="center">3.88</td><td align="center"><b>0.652</b></td><td align="center"><b>0.731</b></td></tr>
<tr><td>CoNSeP</td><td align="center">0.495</td><td align="center">0.158</td><td align="center">3.86</td><td align="center"><b>0.712</b></td><td align="center"><b>0.653</b></td></tr>
<tr><td>PanNuke</td><td align="center">0.660</td><td align="center">0.243</td><td align="center">2.05</td><td align="center"><b>0.734</b></td><td align="center"><b>0.782</b></td></tr>
<tr><th colspan="6" align="left">H&amp;E · One Click per Image</th></tr>
<tr><td>MoNuSeg</td><td align="center">0.676</td><td align="center">0.316</td><td align="center">1.0</td><td align="center"><b>0.834</b></td><td align="center"><b>0.795</b></td></tr>
<tr><td>TNBC</td><td align="center">0.669</td><td align="center">0.224</td><td align="center">1.0</td><td align="center"><b>0.862</b></td><td align="center"><b>0.858</b></td></tr>
<tr><td>CryoNuSeg</td><td align="center">0.492</td><td align="center">0.140</td><td align="center">1.0</td><td align="center"><b>0.790</b></td><td align="center"><b>0.773</b></td></tr>
<tr><td>CPM-17</td><td align="center">0.703</td><td align="center">0.326</td><td align="center">1.0</td><td align="center"><b>0.840</b></td><td align="center"><b>0.846</b></td></tr>
<tr><th colspan="6" align="left">Non-H&amp;E · One Click per Image</th></tr>
<tr><td>CellBinDB</td><td align="center">0.002</td><td align="center">0.619</td><td align="center">1.0</td><td align="center"><b>0.758</b></td><td align="center"><b>0.817</b></td></tr>
<tr><td>Cellpose</td><td align="center">0.012</td><td align="center">0.657</td><td align="center">1.0</td><td align="center">0.628</td><td align="center"><b>0.800</b></td></tr>
<tr><td>Kromp</td><td align="center">0.005</td><td align="center">0.769</td><td align="center">1.0</td><td align="center"><b>0.837</b></td><td align="center"><b>0.880</b></td></tr>
<tr><td>LIVECell</td><td align="center">0.041</td><td align="center">0.628</td><td align="center">1.0</td><td align="center">0.546</td><td align="center"><b>0.671</b></td></tr>
</tbody>
</table>

<sub>AJI ↑ · Supervised Models & Interactive Segmentation. CellViT and Cellpose3 use supervised training. Both CoP models use the same mean number of human clicks per image. See [click reduction & AJI retained](#all-benchmarks) for each baseline.</sub>

### Which Frozen Features Help?

We swap only the encoder used to propagate prompts. SAM3 still decodes every mask. The **0.5B SAM3 encoder** achieves the highest AJI in this test.

| Encoder | Pretraining | Parameters | AJI ↑ |
|:--|:--|:-:|:-:|
| EVA-02-CLIP-E | Image-Text Alignment | 5B | 0.328 |
| DINOv3 | Self-Supervised Learning | 7B | 0.335 |
| SDXL | Text-to-Image Generation | 3B | 0.435 |
| **SAM3** | **Interactive Segmentation** | **0.5B** | **0.731** |

<sub>CoNIC · Frozen Propagation Encoder · Paper Table 5</sub>

## <a name="examples"></a>Where Do Models Miss Cells?

Compare the **red boxes** with the annotations in the same row. The last two images in each example show per-cell SAM3 and group prompting on the same field. [All Six Examples](assets/qualitative.png)

<picture><source media="(max-width: 600px)" srcset="assets/readme/examples-mobile.webp"><img src="assets/readme/examples.webp" width="100%" alt="H&amp;E tissue and non-H&amp;E microscopy. Input, ground truth, CellViT, CA-SAM2, SAM3 and SAM3 + CoP. Red dashed boxes mark missed cells."></picture>

<sub>Colors distinguish individual cell masks. Red dashed boxes mark regions with missed cells in the original comparison. [Seen & Unseen Cell Types](assets/teaser.png)</sub>

## <a name="cost"></a>Interaction Cost & Limits

### What Does the Model Still Compute?

On CoNSeP, CoP uses **3.86 user clicks** per image, yet SAM3 still decodes **566.7 prompts** on average. Propagation takes additional computation.

With the same initial clicks, AJI rises from **0.007 to 0.653**. The timing excludes the user's clicking time.

| Method | Human Clicks | Total Prompts | Time (s) | AJI ↑ |
|:--|:-:|:-:|:-:|:-:|
| SAM3 · 32 × 32 Grid | 0 | 1,024 | 5.45 | 0.209 |
| SAM3 · 64 × 64 Grid | 0 | 4,096 | 20.02 | 0.250 |
| SAM3 · Per Cell | 626.9 | 626.9 | 3.57 | 0.716 |
| SAM3 · Initial Clicks Only | 3.86 | 3.86 | 0.62 | 0.007 |
| **SAM3 + CoP** | **3.86** | **566.7** | **7.46** | **0.653** |

<sub>CoNSeP · Per-Image Means · Supplementary Table S5 · [ACCV Slide 13](https://shjo-april.github.io/Chain-of-Prompts/static/ACCV2026_CoP_Oral_Public.pdf#page=13). Total prompts include human clicks and automatic prompts. Both grids use SAM3's automatic mask generator. Across at least 10 random starts on CoNSeP, SAM3 + CoP reaches 0.653 ± 0.004 AJI.</sub>

### When Is One Click Too Few?

In mixed tissue, a single click often finds just one population. On CoNSeP, clicking one example per type raises AJI from **0.175 to 0.653**.

| Starting Points | CoNIC | CoNSeP | PanNuke |
|:--|:-:|:-:|:-:|
| One per Image | 0.209 | 0.175 | 0.437 |
| **One per Type** | **0.731** | **0.653** | **0.782** |

<sub>SAM3 + CoP · H&E with Type Labels · Supplementary Table S2 · [ACCV Slide 15](https://shjo-april.github.io/Chain-of-Prompts/static/ACCV2026_CoP_Oral_Public.pdf#page=15)</sub>

### Which Cells Are Still Missed?

On CoNSeP, precision rises to **0.985** while recall falls to **0.821**. A cell that SAM3 cannot segment from the correct point remains beyond CoP's reach.

<table>
<thead>
<tr><th rowspan="2" align="left">Dataset</th><th colspan="2">Precision ↑</th><th colspan="2">Recall ↑</th></tr>
<tr><th>SAM3</th><th>+&nbsp;CoP</th><th>SAM3</th><th>+&nbsp;CoP</th></tr>
</thead>
<tbody>
<tr><td>CoNIC</td><td align="center">0.961</td><td align="center"><b>0.972</b></td><td align="center">0.956</td><td align="center">0.868</td></tr>
<tr><td>CoNSeP</td><td align="center">0.968</td><td align="center"><b>0.985</b></td><td align="center">0.918</td><td align="center">0.821</td></tr>
<tr><td>PanNuke</td><td align="center">0.949</td><td align="center"><b>0.953</b></td><td align="center">0.942</td><td align="center">0.908</td></tr>
</tbody>
</table>

<sub>Type-Matched Instances · IoU > 0.5 · Supplementary Table S4 · [ACCV Slide 14](https://shjo-april.github.io/Chain-of-Prompts/static/ACCV2026_CoP_Oral_Public.pdf#page=14)</sub>

## <a name="presentation"></a>ACCV 2026 Oral Presentation

[Slides (PDF)](https://shjo-april.github.io/Chain-of-Prompts/static/ACCV2026_CoP_Oral_Public.pdf) · [PowerPoint (PPTX)](https://shjo-april.github.io/Chain-of-Prompts/static/ACCV2026_CoP_Oral_Public.pptx)

### How Far Does One Click Go?

The yellow circle marks the initial click. CoP adds **32 automatic prompts** in its first round and reaches **61** by round three. Cyan diamonds mark the new prompts in each round.

<picture><source media="(max-width: 600px)" srcset="assets/readme/oral-mobile.webp"><img src="assets/readme/oral.webp" width="700" alt="Starting point with 1 human click, round 1 with 32 automatic prompts and round 3 with 61 automatic prompts on CoNSeP test_2."></picture>

<sub>[Slide 6 of 18](https://shjo-april.github.io/Chain-of-Prompts/static/ACCV2026_CoP_Oral_Public.pdf#page=6) · CoNSeP test_2 · Recorded Run. Slide 2 plays in PowerPoint and appears as a still image in the PDF.</sub>

## <a name="video"></a>Chain-of-Prompts Video Demo

Watch one click produce 81 masks on LIVECell. The English narration uses a synthetic voice.

**[Watch on the Project Page](https://shjo-april.github.io/Chain-of-Prompts/#video)** · [Narrated MP4](https://shjo-april.github.io/Chain-of-Prompts/static/CoP-Demo-EN.mp4) · [English Captions](https://shjo-april.github.io/Chain-of-Prompts/static/CoP-Demo-EN.vtt) · [Silent MP4](https://shjo-april.github.io/Chain-of-Prompts/static/CoP-Demo.mp4) · [GIF](https://shjo-april.github.io/Chain-of-Prompts/static/CoP-Demo.gif)

## Abstract

Cell instance segmentation models trained on cell-specific datasets suffer severe performance drops on out-of-distribution cell types, while interactive foundation models overcome this through per-instance prompting at a cost that is prohibitively expensive for histopathology images containing hundreds to thousands of densely packed instances.

We introduce Group Prompting, a new paradigm that shifts interactive segmentation from per-instance O(N) to per-type O(T), where a single click per cell type suffices to segment all instances of that type. Our key observation is that the frozen image encoder of the Segment Anything Model (SAM) already clusters same-type cells in its feature space before any prompt is given, and that this clustering holds across staining modalities without any training. Exploiting this property, we propose Chain-of-Prompts (CoP), a training-free framework that recursively expands a single user click by (1) identifying reliable same-type locations through non-parametric gating of multi-scale encoder features, and (2) selecting the most spatially distant reliable point as the next prompt to maximize coverage.

On eleven benchmarks, CoP generalizes to both unseen cell types and unseen imaging modalities without any adaptation: with one click per type, SAM3 + CoP retains over 90% of per-instance performance on three cell-type-annotated datasets while surpassing fully-supervised methods, and with one click per image it retains over 95% on eight datasets spanning both H&E and non-H&E imaging.

## <a name="code"></a>Code & Data

Run CoP on the supplied examples, reproduce the recorded comparisons or use the dataset instructions to prepare the benchmarks.

This is the demo release. It contains the training-free inference core, the unified SAM interface, a demo notebook and the redistributable test data (four full test splits and 1-image format samples of three more benchmarks). Evaluation will be added incrementally, so star and watch the repository for updates.

### <a name="-whats-in-this-release"></a>What's in This Release

- **Training-free core (`core/cop.py`).** HSG + FPR + decoding: the entire method in one
  compact file that maps one to one to the paper. It carries **no evaluation, metric, or
  plotting code**, so the method itself is easy to read and reuse.
- **Unified SAM interface (`core/sam`).** A single `ImageSAM(checkpoint, backend)` (and
  `VideoSAM`) API across the SAM family used in the paper: **SAM1-H**, **µSAM (micro-SAM)**,
  **SAM 2.1**, and **SAM3**, plus HQ-SAM, ZIM, and EdgeTAM. Frozen multi-scale encoder
  features are exposed through `encode_image()`, which is exactly what CoP consumes, so
  swapping a backbone is a one-line change.
- **Runnable demo.** [`demo.ipynb`](./demo.ipynb) is an image-only minimal run of CoP on a
  single image.
- **Reproducible hero GIF (`hero_gif/`).** The two scripts and the recorded runs behind the hero
  GIF (see [Reproducing the Hero GIF](#reproducing-the-hero-gif)).
- **Redistributable test data** ships in a unified layout: four full test splits and three 1-image format samples. Recreate the other benchmarks with [DATASETS.md](./DATASETS.md) (see [Datasets](#datasets)).

### <a name="-repository-structure"></a>Repository Structure

```
Chain-of-Prompts/
├── core/
│   ├── cop.py                 # Chain-of-Prompts: HSG + FPR + decoding (the public core)
│   └── sam/                   # Unified SAM interface (SAM1-H, µSAM, SAM 2.1, SAM3, HQ-SAM, ZIM, EdgeTAM)
│       ├── __init__.py        #   ImageSAM / VideoSAM wrappers (encode_image, predict)
│       ├── build_sam.py       #   backend builders
│       ├── predictor.py       #   per-backend predictors
│       ├── configs/           #   model configs
│       └── modeling/          #   sam1 / sam2 / sam3 / zim model code
├── examples/                  # demo image + Figure 2 reference data
├── assets/                    # paper figures, hero GIF and README figures (assets/readme)
├── hero_gif/                  # scripts + recorded runs that reproduce assets/hero.gif
├── demo.ipynb                 # image-only minimal demo
├── data_H@E_typed/            # H&E, cell-type-annotated (CoNIC, CoNSeP, PanNuke)
├── data_H@E_untyped/          # H&E, untyped (MoNuSeg, TNBC, CryoNuSeg, CPM-17)
├── data_non-H@E_untyped/      # non-H&E microscopy (CellBinDB, Cellpose, Kromp, LIVECell)
├── requirements.txt
└── DATASETS.md                # dataset licenses and attributions
```

Where to look first: `core/cop.py` is the entire method; `core/sam/__init__.py` is the one
interface used for every backbone.

### <a name="-installation"></a>Installation

```bash
python3 -m venv venv && source ./venv/bin/activate     # Windows: .\venv\Scripts\activate
python3 -m pip install -r requirements.txt
```

Requirements: Python ≥ 3.10, PyTorch ≥ 2.1, CUDA ≥ 11.8, a single GPU (the demo runs on a
12 GB card).

#### SAM3 Checkpoint (Gated)

SAM3 is released by Meta under the [SAM License](https://ai.meta.com/sam) and is **gated**
on Hugging Face. We do **not** redistribute the weights. To run the demos:

1. Accept the license and request access at the official model page (`facebook/sam3`).
2. Download the checkpoint into a local folder, for example `./checkpoints/sam3/`.
3. Point the notebooks to it via `MODEL_DIR`.

```python
from core.sam import ImageSAM
model = ImageSAM("./checkpoints/sam3", "sam3")     # backend in {sam1, sam2, sam3, zim}
```

### <a name="-quick-start"></a>Quick Start

Minimal, image only:

```python
import cv2
from core.sam import ImageSAM
from core.cop import ChainOfPrompts

model = ImageSAM("./checkpoints/sam3", "sam3")
cop   = ChainOfPrompts(model)

image  = cv2.imread("./examples/CoNSeP_test_2.png")     # BGR
clicks = [(292, 395), (171, 539), (684, 958)]           # one click per cell type
label_map, overlay, info = cop.segment(image, clicks)
print(info["num_instances"], "cells from", info["num_clicks"], "clicks")
```

- [`demo.ipynb`](./demo.ipynb): one click per cell type, round by round, on a single image.

### <a name="-reproducing-the-hero-gif"></a>Reproducing the Hero GIF

<img src="assets/hero.gif" width="100%" alt="The same clicks with and without CoP on CoNSeP and LIVECell.">

<sub>The same clicks with and without CoP, on an H&E image (CoNSeP) and a label-free phase-contrast image (LIVECell). SAM3 alone segments only the clicked cells (AJI 0.009 and 0.004), while CoP reaches AJI 0.451 and 0.699 from the same 3 clicks and 1 click. Clicking every cell takes 245 and 87 clicks to reach 0.499 and 0.748.</sub>

The GIF above is drawn from real runs: every mask, click, and AJI value in it comes from the
recorded outputs in [`hero_gif/results`](./hero_gif/results). It is built in two steps.

```bash
python hero_gif/build_gif.py                               # CPU: recorded runs -> assets/hero.gif
python hero_gif/run_models.py --ckpt ./checkpoints/sam3    # GPU: rerun both scenes -> outputs/hero_gif
```

- [`build_gif.py`](./hero_gif/build_gif.py) composes the frames from
  [`scenes.json`](./hero_gif/scenes.json) (images, clicks, captions) and the recorded runs, with
  no model. With the Segoe UI of Windows 10 and Pillow 11.3.0 it reproduces `assets/hero.gif`
  byte for byte. Without Segoe UI it falls back to DejaVu Sans: same layout, different glyphs.
- [`run_models.py`](./hero_gif/run_models.py) reruns SAM3 on both scenes and reports whether the
  recorded run is reproduced exactly. Per scene it runs CoP from the scene's clicks, the same
  clicks without CoP, and per-cell clicking (the same clicks first, then the centroid of every
  other ground-truth cell in id order), scoring the exact AJI as the clicks accumulate. Pass
  `--out hero_gif/results` to build the GIF from your own run.

| Scene | Cells | Clicks | Same clicks, w/o CoP | w/ CoP | Every cell clicked, w/o CoP | Clicks for w/o CoP to match |
|---|--:|--:|--:|--:|--:|--:|
| H&E: CoNSeP `test_2` | 245 | 3 | 0.009 | **0.451** | 0.499&nbsp;(245&nbsp;clicks) | 212 |
| Non-H&E: LIVECell `SKOV3_Phase_F4_1_01d00h00m_3` | 87 | 1 | 0.004 | **0.699** | 0.748&nbsp;(87&nbsp;clicks) | 82 |

Values are AJI against the ground truth for one recorded run per image. They are not benchmark
averages (see [Results](#results)), and for CoNSeP `test_2` they are not the numbers of Figure 2,
which comes from the paper's own run of the same image and clicks.

- **Ground truth.** The LIVECell pair ships in `data_non-H@E_untyped/LIVECell/test/`. CoNSeP is
  not redistributable, so `run_models.py` needs its instance mask at the path given in
  `scenes.json` (`build_gif.py` does not).
- **Click order.** A mask that overlaps two or more existing cells is rejected, so per-cell
  clicking depends on the order of the clicks. The GIF fixes it to the ground-truth id order.
- **LIVECell click.** The click follows the paper's rule (a random reliable cell) at seed 3,
  which lands on a central cell. Seeds 0 to 9 give AJI 0.44 to 0.72 (mean 0.63); their clicks are
  the `seed_clicks` of `scenes.json`.
- **Environment.** The recorded run used PyTorch 2.8.0 (CUDA 12.8). Results on a single image
  vary with the numerical environment (PyTorch, CUDA, GPU), because the propagated points are
  not identical across machines. The same script on another GPU with PyTorch 2.7.0 (CUDA 11.8)
  gave AJI 0.4505 w/ CoP and 0.5058 with every cell clicked on CoNSeP (recorded: 0.4508 and
  0.4987), 0.6600 and 0.7508 on LIVECell (recorded: 0.6993 and 0.7477), and 0.47 to 0.72
  (mean 0.66) over the ten seed clicks. `run_models.py` lists what differs from the recorded
  run, and the committed GIF always shows the recorded one.

### <a name="-datasets"></a>Datasets

CoP is evaluated on **eleven benchmarks** on their official test splits, reorganized into a
single unified layout and grouped along two axes: **staining** (H&E vs. non-H&E) and
**type annotation** (typed vs. untyped):

```
data_H@E_typed/                                          # H&E, cell-type-annotated  (one click per type)
├── CoNIC/test/{image, mask_instance, mask_semantic}     #   4,980 images · 256×256      · 6 types
├── CoNSeP/test/{image, mask_instance, mask_semantic}    #      14 images · 1000×1000    · 7 types
└── PanNuke/Fold3/{image, mask_instance, mask_semantic}  #   2,722 images · 256×256      · 5 types  (eval split = Fold3)

data_H@E_untyped/                                        # H&E, untyped  (one click per image)
├── MoNuSeg/test/{image, mask_instance}                  #      14 images · 1000×1000
├── TNBC/test/{image, mask_instance}                     #      10 images · 512×512
├── CryoNuSeg/test/{image, mask_instance}                #      10 images · 512×512
└── CPM-17/test/{image, mask_instance}                   #      32 images · 500–600 px

data_non-H@E_untyped/                                    # non-H&E microscopy, untyped  (one click per image)
├── CellBinDB/test/{image, mask_instance}                #     303 images · 256×256      (DAPI subset)
├── Cellpose/test/{image, mask_instance}                 #      68 images · 135–576 px
├── Kromp/test/{image, mask_instance}                    #      37 images · 430–1024 px
└── LIVECell/test/{image, mask_instance}                 #   1,512 images · 520×704       (label-free phase-contrast)
```

Within a dataset the subfolders share one filename per example: `image` is the input crop,
`mask_instance` is the instance label map (instance id encoded as B·256 + G, gap-free, decoded
by unique RGB color), and `mask_semantic` (typed datasets only) is the per-cell-type label map
(0 = background, 1..T). Together the eleven test splits total **9,702 images**.

Only data we are licensed to redistribute is published here: **full** test splits of **MoNuSeg,
TNBC, CryoNuSeg, and Cellpose**, and a **1-image format sample** of **CoNIC, PanNuke, and
LIVECell** (redistributable but large; LIVECell also ships the image used in the hero GIF). The
datasets with no clear redistribution license
(**CoNSeP, CPM-17, CellBinDB, Kromp**) are **not shipped**; download them from their official
sources and recreate the layout. Full source links, licenses, and per-dataset statistics are in
[DATASETS.md](./DATASETS.md).

## <a name="bibtex"></a><a name="-citation"></a>Citation

```bibtex
@InProceedings{Jo_2026_ACCV,
    author    = {Jo, Sanghyun and Lee, Seo Jin and Hong, Seohyung and Gang, Yoorim and Kim, Hyeongsub and Seo, Hyungseok and Kim, Kyungsu},
    title     = {One Click per Cell Type Suffices: Training-free Group Interaction for Cell Instance Segmentation},
    booktitle = {Proceedings of the Asian Conference on Computer Vision (ACCV)},
    month     = {December},
    year      = {2026},
    pages     = {471-486}
}
```

<sub>[ACCV 2026 Proceedings](https://openaccess.thecvf.com/content/ACCV2026/papers/Jo_One_Click_per_Cell_Type_Suffices_Training-free_Group_Interaction_for_ACCV_2026_paper.pdf) · [Oral Session 8: Segmentation & Medical Imaging](https://accv2026.org/conference-program/#oral-8). The [program book](https://accv2026.org/wp-content/uploads/2026/12/accv2026_program.pdf#page=6) reports 36 oral presentations from 1,308 submissions (2.75%), with 373 papers accepted (28.5%). Also selected as one of 10 spotlight talks at [NeurIPS 2026 Workshop ASCI](https://asci.artificialintelligencepathology.org/#asci-spotlights) (AI at Scale for Clinical Impact: Cancer Pathology Foundation Models). The workshop version is non-archival: it is not included in the workshop proceedings, so please cite the ACCV 2026 paper.</sub>

## <a name="-acknowledgements"></a>Acknowledgements

CoP is a successor to our annotation-free cell segmentation work
[COIN (ICCV 2025)](https://github.com/shjo-april/COIN). We thank the SAM3 and µSAM teams for
releasing their models and the dataset creators and annotators who made these comparisons possible.

## <a name="-license"></a>License

Our first-party code is released under [**CC BY-NC 4.0**](https://creativecommons.org/licenses/by-nc/4.0/)
(Creative Commons Attribution-NonCommercial 4.0; full text in [LICENSE](./LICENSE)): free for **non-commercial academic
research and education** with attribution. Any commercial use requires prior written
permission. For commercial licensing, please contact **both**:

- Sanghyun Jo: sanghyun.jo@snu.ac.kr
- Kyungsu Kim: kyskim@snu.ac.kr

The vendored Segment Anything model code under `core/sam` and the SAM3 weights are
governed by Meta's [SAM License](https://ai.meta.com/sam). Datasets follow their original
licenses (see [DATASETS.md](./DATASETS.md)). The logos under `hero_gif/logos` and
`assets/readme` belong to their institutions and are not covered by this license.
