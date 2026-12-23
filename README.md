
# DBS Lead Segmentation

Segments DBS leads on post-op CTs. Everything runs on your own computer: scans are never uploaded.

Research use only, not for clinical decisions.

## 1. Download

Get the latest `LeadSeg-<version>.zip` from this repository's [**Releases** page](https://github.com/Radiology-Morrison-lab-UCSF/DBS-Lead-Segmentation/releases/latest) and unzip it somewhere permanent. Keep the folder together. 

## 2. Pick a version

All three versions use the same model and give the same results.

| Version | How to start | You need |
|---|---|---|
| **Web app** | Double-click `WebGUI/Start LeadSeg.command` (Mac) or `WebGUI/Start LeadSeg.bat` (Windows). The first time on a Mac: right-click → Open. On MacOS, you may need to go to Privacy & Security in settings and allow LeadSeg.Command Open Anyway | Chrome or Edge, and [Node.js](https://nodejs.org) or Python 3 |
| **Command line** | Run `CommandLine/leadseg` (Windows: `leadseg.cmd`) and answer the questions. | [Node.js](https://nodejs.org) 20+ |
| **3D Slicer** | In Slicer: Edit → Application Settings → Modules → add the `Slicer/` folder → restart. Then Modules → Segmentation → **DBS Lead Segment**. | 3D Slicer 5.8+ and [Node.js](https://nodejs.org) 20+ |

## 3. Segment

1. Open a post-op CT (`.nii` or `.nii.gz`), or a whole folder of CTs.
2. Remove the skull: in the web app press **Deskull**; the command line and 3D Slicer do it for you.
3. Choose your lead type (optional, for a true-size lead model).
4. Press **Run** (3D Slicer: **Segment**).

Results are saved next to each CT:

- `<ct>_segmentation.nii.gz`: the segmented leads
- `<ct>_leadmodel_segmentation.nii.gz`: the true-size lead model (if a lead type was chosen)

## Help

`README.txt` inside the zip explains each version in more detail.

## Videos

Each version, start to finish: one CT, then a folder of CTs (batch).

**Web app**

https://github.com/user-attachments/assets/f215d726-8794-4f66-ac0b-61037c86bd11

**3D Slicer**

https://github.com/user-attachments/assets/41065956-2d66-4d4f-9b95-0b4edc3f0115

**Command line**

https://github.com/user-attachments/assets/38182f10-e1be-402b-8c0d-10bf6b439c82

## Running from source

You need Git and Node.js 22.12 or newer.

```sh
git clone https://github.com/Radiology-Morrison-lab-UCSF/DBS-Lead-Segmentation.git
cd DBS-Lead-Segmentation
npm ci
node tools/fetch_models.mjs
```

- Web app: `npm run dev`, then open http://localhost:5173 in Chrome or Edge.
- Command line: `npm run leadseg`
- 3D Slicer: in Slicer, **Edit → Application Settings → Modules → Additional module paths**, add the
  `slicer/Scripts` folder of your clone and restart Slicer. The module is **DBS Lead Segment** (under Segmentation).

### Building the release zip

Build on macOS or Linux, after the steps above (including the model download). You also need `zip`, `unzip`, Python 3
with pip, and an internet connection (the build downloads the skull-removal tool, MindGrab, from PyPI).

```sh
npm run release
```

The zip appears in `release/`. If the log warns that MindGrab or the Slicer module was not included, fix that before
publishing.

## Manual segmentations

[`segmentations/`](segmentations) holds the manual lead segmentations (two raters) for the 24 public CTs
used to test LeadSeg in our paper: 14 from open-DBS and 10 from the Lead-DBS tutorial data. The CTs are
not included. See [`segmentations/README.md`](segmentations/README.md) for the sources and file names.

## Not a registered medical device

This repository and its associated code is not a registered medical device and has not undergone third-party
testing or verification of any kind.

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an
"AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

## Licenses

Copyright 2026 Eric Cito and UCSF. Licensed under the Apache License, Version 2.0 (the "License"); you may not use
this file except in compliance with the License. You may obtain a copy of the License at
<http://www.apache.org/licenses/LICENSE-2.0>

## Credits

Skull removal: [MindGrab](https://brainchop.org) (Brainchop). Viewer: [NiiVue](https://github.com/niivue/niivue).
Inference: [ONNX Runtime](https://onnxruntime.ai).

Software development was assisted by [Claude Code](https://claude.com/claude-code) (Anthropic).
