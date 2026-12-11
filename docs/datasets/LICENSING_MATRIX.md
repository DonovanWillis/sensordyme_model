# Dataset licensing and compatibility matrix

Checked 2026-12-10. This file records what each licence says and where it was read.
It is not legal advice. **Counsel must confirm before any model trained on these data
ships.** "UNVERIFIED" means the claim was not read on a primary source. Licence classes
are the ones in `evaluation/manifest.py` (`commercial_training`, `evaluation_only`,
`research_only`, `own_collection`).

Detector in production: DAMO-YOLO-T (Apache-2.0 weights, trained on COCO train2017),
COCO-80 label names, run on Hailo-8L. MediaPipe face, hands and pose run on the CPU.
"Compatible" means the labels map onto the classes the modules already read
(`dataops/classes.py`).

## Acquired or audited

| Source | Size | Classes / annotations | Licence and commercial status | Attribution | Compatibility with current models | Conversion | Storage | Contribution | Downloaded | Integrated | Train / eval |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **COCO 2017 val** | 5,000 images, 1.8 GiB with archives | 80 classes (boxes and masks), 17-keypoint person, captions | Annotations CC BY 4.0 (cocodataset.org/#termsofuse). Images carry a per-image Flickr licence from the json `licenses` table. Ids were verified against their names: 1, 2, 3 are NonCommercial; 6 is NoDerivs; 4, 5, 7, 8 are commercial. **Subset**: 1,279 commercial-safe (857 BY, 417 BY-SA, 5 no-known-copyright, 0 US Gov), 246 BY-ND marked eval-only, 3,475 NC excluded | COCO Consortium CC BY 4.0, plus the image's `flickr_url` and licence. COCO ships no author names | Native: the base model's own label space and keypoint format (MediaPipe pose maps to 17 kp) | none. A commercial-safe COCO json and YOLO txt are in `processed/` | `raw/coco2017/2017` | person and household-object AP; pose ground truth for falls and posture | **yes**. sha1 matches GluonCV's published values; zip CRCs pass | manifest `coco2017-val`, holdout lock, FiftyOne, Label Studio | **eval**. Note: val2017 is *not* in DAMO's training set, so it is a fair benchmark. The commercial-safe subset may also be fine-tuned on. |
| **Open Images V7 subset `sd-subset-v1`** | 10,350 images (5,165 val + 5,185 test), 3.1 GiB | 23 SensorDyme classes: 33,693 boxes; person 8,964, window 8,164, chair 3,170, table 2,559, bottle 1,941, ... scissors 7 | Annotations CC BY 4.0 (Google). Images are "listed as having a CC BY 2.0 license" with no warranty. **Each image's `License` field was checked: all 10,350 are exact CC BY 2.0**; none was excluded for licence. 1,986 rotated images were excluded | Per image: title, author, profile, URL (`processed/.../attribution.csv` and the file list) | 20 classes map to COCO-80 names. Door, window and stairs are `extra:*` and need a new head | COCO json + YOLO txt in `processed/`. Group-of boxes become `iscrowd`. Each image lists `sd_unverified_categories`, because OI boxes are exhaustive only for human-verified classes | `raw/openimages-v7` | household and security context, phones, person look-alikes, new classes (door, window, stairs) | **yes**. Metadata md5 matches the server's `x-goog-hash`; image md5 matches the S3 ETag | manifest, holdout lock (author-grouped) | **eval now**; commercial fine-tuning candidate |
| **State Farm Distracted Driver** (already in the repo) | 6.2 GB on disk (22,424 labelled + 79,726 unlabelled test) | c0-c9 driver activities, 26 subjects | Kaggle competition rules: "solely for the purpose and duration of the Competition"; no redistribution (read via the Wayback copy of the rules text). **Commercial: NO** | n/a | Off-domain (passenger-side mount); classification labels only | `prepare_state_farm.py` | repo `data/state_farm` (audited in place) | internal regression baseline for phone, person and face availability | already present | used by `benchmarks/accuracy_state_farm.py` | **requires licence permission** for any product use. Internal regression only, never release evidence |

## Not downloaded: requires licence permission (owner decides)

| Source | Size | Annotations | Licence / commercial | Registration | Contribution if licensed |
|---|---|---|---|---|---|
| **UR Fall Detection** | 70 sequences (30 falls, 40 ADL), Kinect RGB-D + accelerometer | fall/ADL | CC BY-NC-SA 4.0, "non-commercial academic use"; commercial use means contacting the authors (fenix.ur.edu.pl/~mkepski/ds/uf.html) | none | fall-event evaluation |
| **NTU RGB+D 120** | ~2.3 TB (skeletons ~10 GB) | 120 actions, 3D skeleton, depth, IR | Release Agreement: academic research only; commercial use needs ROSE Lab permission; no redistribution or derived public datasets (rose1.ntu.edu.sg) | institutional account; independent projects do not qualify | fall and ADL pose sequences |
| **"Infant Care Video Dataset" (DUA)** | — | — | No dataset by this exact name was found. The nearest DUA datasets are BabyView (Databrary; the access agreement bans commercial use), GaTech MMDB (IRB + DUA) and NICU-Care (IEEE DataPort, licence UNVERIFIED). **None is commercially usable as found** | PI-level agreement | baby monitoring |
| Le2i fall | 190 videos | fall/ADL | CC BY-NC-SA 3.0 per secondary sources (UNVERIFIED; the site is behind a bot wall) | — | falls |
| OmniFall | 14,982 videos / 33 h | 16-class temporal segments | CC BY-NC(-SA) 4.0 (HF README); media belong to their owners | none | falls (staged + wild + synthetic) |
| UP-Fall | 17 subjects x 11 activities | fall/ADL | **no licence published**: ask the authors | none | falls |
| Toyota Smarthome | 16k clips, 31 ADL (UNVERIFIED) | ADL, faces blurred | academic only (search snippet; UNVERIFIED) | request form | elderly ADL |
| ETRI-Activity3D | 112,620 samples, 50 elderly subjects | 55 actions, RGB-D + skeleton | EULA: research only, not commercial; data must be discarded after the EULA term | signed EULA | elderly ADL |
| MPII Human Pose | 25k images | 16 joints, 410 activities | annotations Simplified BSD, but "Commercial use is not allowed… authors do not have the copyright for the images" | none | pose |
| COCO-WholeBody | COCO images | 133 keypoints | "ONLY for research and non-commercial use" | — | hands and face keypoints |
| Objects365 | ~2M images, 365 classes | boxes | CC BY 4.0 text, but "for the academic purpose only"; the images are not distributed. **Treat as no** | registration | household objects |
| CrowdHuman | 15k train images, 470k people | head, visible-body and full-body boxes | non-commercial research only | accept terms | occluded-person detection |
| MOT17 / MOT20 | 5.5 / 5.0 GB | tracked boxes | CC BY-NC-SA 3.0 | none | ID-switch evaluation |
| DMD (Vicomtech) | ~25 TB raw | gaze, hands, drowsiness, distraction | CC BY-NC-ND 4.0, academic | 18+ | driver attention |
| Drive&Act | 12 h, 29 sequences | 83 activity labels | "Usage for research only" | — | driver attention |
| EPIC-KITCHENS-100 | ~740 GB+ | actions, objects | CC BY-NC 4.0; permission by email | — | household activity |
| Charades | 9.8k videos (UNVERIFIED) | 157 actions | AI2 non-commercial (UNVERIFIED) | — | household activity |

## Commercially usable candidates (not yet acquired)

| Source | Licence | Why it is useful | Caveat | Next step |
|---|---|---|---|---|
| **CAUCAFall** (data.mendeley.com/datasets/7w7fccy7ky/4) | CC BY 4.0 (data and media) | real in-home falls, IR camera: close to our night mode; 5 fall types + 5 ADL | small (~100 videos, 10 subjects). Check the subjects' consent wording before use | top candidate for falls evaluation. Acquire with `dataops.download` once the owner approves |
| **GMDCSA-24** (GitHub) | MIT (repo licence metadata; LICENSE text not read) | 160 fall/ADL videos, 4 subjects | confirm the LICENSE file and consent with the authors | second fall candidate |
| **LVIS v1** | annotations CC BY 4.0 (UNVERIFIED on the primary site) | 1,203 long-tail classes on COCO images | same per-image Flickr filter as COCO | only if long-tail household classes are needed |
| **HaGRID** | CC BY-SA 4.0 variant (no NC) | 33 hand gestures, 1.09M images | 1.5 TB; publicity rights not granted | only if gesture control is added |
| AVA / Kinetics labels | annotations CC BY 4.0 | action taxonomy | the YouTube videos are **not** licensed | taxonomy reference only |

**Gaps.** No commercially licensed public dataset was found for driver monitoring,
elderly ADL, crowd tracking or infant monitoring. Those need either a negotiated
licence or our own consented collection (`docs/DATASET_COLLECTION.md`, `own_collection`
licence class), and hard negatives from devices (`docs/datasets/ANNOTATION_WORKFLOW.md`).
