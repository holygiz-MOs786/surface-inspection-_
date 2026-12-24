# AI-Based Industrial Surface Defect Inspection & PLC-Controlled Rejection System

A Python, OpenCV and Streamlit application that takes a metal-surface image from dataset to PASS/FAIL decision, then acts on the decision in a simulated PLC reject station.

![PLC simulation](docs/plc_simulation.png)

> **Synthetic and simulated.** The bundled images are drawn by code, not taken in a factory. The conveyor, sensor, camera trigger, PLC and pneumatic cylinder are software. No hardware is connected.

## Deploy on Streamlit Community Cloud

1. **Extract the ZIP.** Open the extracted folder `surface-inspection`.
2. **Create a GitHub repository.** On github.com choose New repository, make it Public, and create it.
3. **Upload the files.** In the repository choose *Add file > Upload files*. Drag in everything **inside** `surface-inspection`, so that `app.py` sits at the top level. Choose *Commit changes*. All files fit in one upload.
4. **Connect Streamlit.** Sign in at https://share.streamlit.io with GitHub, choose *Create app*, and pick your repository and the branch `main`.
5. **Deploy.** Set the main file path to `app.py`. Under *Advanced settings* choose Python **3.13** (3.12 also works). Choose *Deploy*.

The first build installs the packages and takes a few minutes. No API keys or secrets are needed. If the colours look different, the hidden `.streamlit` folder was not uploaded; the app still works.

## Run on your computer

Needs Python 3.12 or newer.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Pages

| Page | What it does |
|---|---|
| System overview | Workflow, status, what is real and what is simulated |
| Dataset management | Browse, upload images or a ZIP, split, statistics, bad-file handling, export |
| Image labelling | Label one by one or in a table, add categories, move images |
| Image processing | Resize, grayscale, blur, threshold, Canny, morphology, contours, texture features |
| Model training | Train, compare, confusion matrix, learning curves, check on 200 new images |
| Live inspection | Category, confidence, PASS/FAIL, defect marking, configurable rules |
| PLC & actuator simulation | Conveyor, sensor, camera, PLC, reject cylinder, emergency stop, counters |
| History & reports | Filters, CSV and HTML report download |

## Models and measured results

Results from the bundled data with the default split (168 training, 36 validation, 36 test) and seed 42. "New images" are 200 further synthetic images outside every split. The app calculates all numbers live.

| Model | Test accuracy | Accuracy on new images | Defects missed on new images |
|---|---|---|---|
| HOG + SVM (baseline) | 75 % | 72.0 % | 13.3 % |
| Random Forest, 35 texture and surface features | 100 % | 97.5 % | 2.7 % |
| Small CNN, written in NumPy | 100 % | 97.0 % | 4.0 % |

**Do not present these as factory performance.** The test set is small, and all images come from the same generator. Real parts bring glare, dirt and new defect types, so the models need real labelled images before any production use.

How leakage is prevented: identical images are removed on import, the split is fixed before features are calculated, settings are chosen on the validation set, and the test set is scored once. A test also trains on shuffled labels and confirms that accuracy falls to near chance. Two different photos of the same part are not recognised as duplicates; keep them in one split yourself.

## Limitations

- **Transfer learning is left out.** PyTorch or TensorFlow would slow the build and could exceed the memory of a free server. The CNN is small but real, with its own backpropagation.
- **Defect marking uses OpenCV background subtraction**, separate from the classifier. It suits local defects. Roughness covers the whole part, so it gets a heat map instead of boxes.
- **Confidence is the model's own estimate**, not a guarantee.
- **The emergency stop is a teaching model.** A real one is a hard-wired safety circuit.
- **Storage is temporary.** Uploads, labels, trained models and history live in the browser session. They disappear when the page reloads or the app sleeps or restarts. Download the history CSV and the dataset ZIP to keep them.

## Connecting a real PLC later

`core/plc_link.py` defines one call, `send_result(part_id, decision, confidence)`. The app uses `SimulatedLink`. `ModbusTcpLink` is a template with a register map that writes the same result over Modbus TCP. It is not used by the app and has not been tried on hardware. Streamlit Community Cloud cannot reach a PLC on a factory network, so a real cell would run on an industrial PC beside the line.

## Project structure

```
app.py                  start file and navigation
core/                   dataset, processing, features, models, CNN, rules, PLC logic
views/                  the eight pages and the animated line
data/sample_dataset.zip 240 labelled synthetic images, read directly by the app
data/demo_upload/       12 extra images for Live inspection, never used in training
scripts/                rebuilds the synthetic dataset
tests/                  run with: pip install pytest && pytest
```

The dataset stays zipped because GitHub accepts at most 100 files per web upload. Do not extract it.

## GitHub repository description

> Industrial surface defect inspection demo: OpenCV processing, HOG+SVM, Random Forest and CNN models, PASS/FAIL rules and a simulated PLC reject station. Python and Streamlit. Synthetic data.

## 60-second demonstration

Open the app a few minutes early so that it is awake.

| Time | Show | Say |
|---|---|---|
| 0-10 s | System overview | "This takes a surface image all the way to a reject decision. The images are synthetic and the PLC is simulated; the vision and control logic run live." |
| 10-20 s | Image processing | "Background subtraction and contours turn a scratch into something I can measure: length, area and shape." |
| 20-32 s | Model training | "The split is fixed before training. I watch missed defects, not only accuracy, because an escape costs more than a false reject." |
| 32-42 s | Live inspection, choose pitting 001, Inspect | "Category, confidence, location, and a rule that turns them into FAIL." |
| 42-60 s | PLC simulation, Start conveyor | "The sensor detects the part and the camera triggers. The PLC tracks it by number and fires the cylinder on a FAIL. With no result in time, it rejects as a precaution. Next I would use real images and a real PLC over Modbus TCP." |
