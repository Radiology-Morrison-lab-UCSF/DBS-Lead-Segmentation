LeadSeg — DBS lead segmentation in your browser
================================================

Segments DBS leads in a post-op CT with a U-Net and 3D post-processing.
Everything runs on this computer; scans are never uploaded.

THIS FOLDER: three ways to run the same segmentation, sharing one copy of the models
  WebGUI/        the app, in your browser (below: START)
  CommandLine/   leadseg, for terminals and servers (below: COMMAND LINE)
  Slicer/        the module for 3D Slicer (below: 3D SLICER)
  models/        the U-Net models, used by all three
  mindgrab/      Brainchop's MindGrab skull removal, used by the command line and Slicer
  licenses/      third-party licences
  Keep these together: the three tools find models/ and mindgrab/ next to them.
  All three run the same engine, so the same CT and settings give the same mask in each.

START (the app: WebGUI/)
  macOS:   double-click "Start LeadSeg.command" in WebGUI/
           (first time: right-click it → Open → Open, because it was downloaded from the internet)
  Windows: double-click "Start LeadSeg.bat" in WebGUI/
  Or in a terminal in WebGUI/:  node serve.mjs   or   python3 serve.py

  LeadSeg opens in Google Chrome (or Edge / Brave / Chromium) if installed, otherwise in your default
  browser at http://localhost:5173 (or the next free port). If it opens in Safari or Firefox, copy the
  address into Chrome or Edge for full speed. Keep the small terminal window open while you use LeadSeg;
  close it to stop.

NEEDS
  - Google Chrome or Microsoft Edge (for WebGPU; other browsers fall back to the much slower CPU).
  - Node.js or Python 3, only to run the tiny local web server. macOS usually offers to install Python
    the first time; or install Node from https://nodejs.org. (The command line, below, needs Node.)

USE
  Open a CT (.nii / .nii.gz). If it still has the skull, press Deskull and check the result. Choose the model and lead type, press Run. Save writes
  <ct>_segmentation.nii.gz (and <ct>_leadmodel_segmentation.nii.gz). Open → Folder (batch) segments a
  whole folder. See the ⓘ About box in the app for the controls.

COMMAND LINE (CommandLine/; no browser, e.g. on a server)
  "leadseg" (in CommandLine/) runs the same pipeline as the app from a terminal: MindGrab deskull, the model,
  hole fill and the lead model. It uses the models in models/ and needs Node.js 20 or newer
  (https://nodejs.org). The first time, it offers to install its two parts (needs internet, ~300 MB; or run
  "npm install" in CommandLine/ yourself).

  Easiest: double-click "leadseg" (Windows: "leadseg.cmd") in CommandLine/, or in a terminal in CommandLine/ run ./leadseg
  with nothing after it. It asks for the CT or folder, offers the recommended settings, asks the rest only if
  you want to change them, shows the same run as a one-line command, and runs it.

  Recommended settings (what you get with no options): remove the skull with MindGrab, model 1, hole fill
  and gap fill on, run on the CPU, results next to each CT.

  One line, in a terminal in CommandLine/ (Windows: "leadseg" instead of "./leadseg"):
    ./leadseg /path/to/CT.nii.gz
        → CT_segmentation.nii.gz next to the CT, with the recommended settings
    ./leadseg /path/to/study --lead "Medtronic 3389 / 3387"
        → every *CT* file in the folder and its subfolders, plus a lead model for each
    ./leadseg /path/to/study --folds 1,2,3,4,5 --out /path/to/results --skip-existing
        → the 5-model ensemble, results in another folder (subfolders kept), CTs already done are left out
    ./leadseg --help
        → all options
  If you see "permission denied", run it as:  sh leadseg

  Useful options:
    --folds 1 | 1,2,3,4,5      one model (default 1) or the ensemble
    --lead NAME                "Medtronic 3389 / 3387", "Medtronic SenSight", "Boston Scientific Vercise",
                               "Abbott Infinity", or a diameter in mm
    --device cpu|webgpu|cuda   cpu works everywhere (default); webgpu uses the GPU for MindGrab and the model
                               (about 2x faster on a Mac; everything stays fp32);
                               cuda needs a Linux NVIDIA GPU (in CommandLine/: npm install --onnxruntime-node-install=cuda12)
    --no-deskull               the CTs are already deskulled (by default the skull is removed first)
    --save-deskulled           also save <ct>_deskulled.nii.gz
    --out DIR                  write results there instead of next to each CT
    --skip-existing            leave CTs that already have <ct>_segmentation.nii.gz
  Deskulling: the mindgrab/ folder has Brainchop's native MindGrab for Linux, macOS (Apple Silicon) and Windows,
  used automatically: on an NVIDIA GPU server (--device cuda) it deskulls on the GPU in about 2 s per scan. Deskulling
  may run in fp16; the lead segmentation always runs in fp32. --mindgrab builtin uses the app's MindGrab instead.

  Outputs have the same names as in the app: <ct>_segmentation.nii.gz and
  <ct>_leadmodel_segmentation.nii.gz, plus leadseg_summary.csv (one row per CT). Time per CT is about
  1 minute on a recent CPU (fold 1), about 40 s with --device webgpu on a Mac; the ensemble takes about 5
  times as long.

3D SLICER (Slicer/: the DBS Lead Segment module)
  Slicer/ is the module for 3D Slicer (5.8 or newer). It segments with the same engine as the app and the command
  line (CommandLine/ and models/ of this folder), so its masks are identical to theirs. It needs Node.js 20 or
  newer (https://nodejs.org), like the command line; the first time, it offers to install the command line's parts.
  Add it once (keep this folder where it is; the module finds the engine through it):
    Slicer > Edit > Application Settings > Modules > Additional module paths > Add: choose the Slicer/ folder of this
    LeadSeg folder > OK > restart Slicer.
  Then: Modules > Segmentation > DBS Lead Segment. Load a CT, pick the model (fold 1, or the ensemble), Segment.
  The mask is saved next to the CT as <ct>_segmentation.nii.gz, as in the app. A CT stored in another orientation
  (e.g. sagittal) is reordered to axial for the model automatically, everywhere (app, command line, Slicer).
  Where it runs: the GPU (WebGPU) on a Mac, else the CPU. To change it, in Slicer's Python console:
    qt.QSettings().setValue("DBSLeadSegment/engineDevice", "cpu")     # or "webgpu", or "cuda" (Linux NVIDIA)

Research use only — not for clinical decisions. Not a registered medical device; provided "as is", without
warranties of any kind.

Licence: Copyright 2026 Eric Cito and UCSF. LeadSeg, including the model weights in models/, is licensed under the
Apache License, Version 2.0: see licenses/LICENSE.

Credits: skull removal uses Brainchop's MindGrab (https://brainchop.org; MIT licence; Fani et al., NeuroImage
2026). Viewer: NiiVue (https://github.com/niivue/niivue; BSD 2-Clause licence). Inference: ONNX Runtime
(https://onnxruntime.ai; MIT licence). Their licences and third-party notices are in licenses/, and
licenses/THIRD_PARTY_NOTICES-WebGUI.txt lists every library bundled into the web app with its licence.
