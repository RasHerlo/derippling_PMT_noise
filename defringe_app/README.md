# Defringe v4

Windows app that removes periodic PMT / scan fringe from two-channel microscope recordings, then leaves a folder the suite2p repo can pick up for motion correction and segmentation.

This app only defringes. It does not run suite2p.

Download `DefringeV4.exe` from the GitHub release and run it. Python does not need to be installed. The first start is slow because Windows unpacks the program. An unsigned exe shows SmartScreen once: choose **More info**, then **Run anyway**.

## What to point it at

Choose the folder that contains one or more trials like this:

```text
<trial>/
  Experiment.xml          optional, but used when it is present
  DATA/
    ChanA/ChanA_stk.tif
    ChanB/ChanB_stk.tif
```

Both names must be exact, and both stacks must sit under a folder named `DATA`. The app walks every such pair under the folder you select, so one root can hold a whole overnight queue. ChanA and ChanB are cleaned as separate stacks.

`Experiment.xml` is a ThorImage file. When it is present, the computer name and the raster settings (pixel count, frame rate, field size, scan mode, averaging, flyback, two-way alignment) pick a fringe prior from the catalog shipped inside the exe. If the XML is missing or unreadable, that stack still runs, from a fresh seed, and a `DEFRINGE_WARNING_NO_EXPERIMENT_XML.txt` file is written next to the raw TIFF.

The raw TIFF is never overwritten.

## What the window does

1. **Browse** or type the data root, then **Scan**. The list shows every channel stack, and how many already have a finished `defringe_v4` folder.
2. **Start batch**. Stacks run one after another. The log shows which stack is running, frame progress, and an estimate for the rest of the queue.
3. **Stop after current stack** finishes the stack already in progress and leaves the rest unstarted. Start the same folder again later. Finished folders are skipped.

Leave the computer awake. Closing the window during a run waits until the current stack finishes, then closes. A stack is a long job. A full recording can take hours, which is why the queue is meant to run overnight.

The algorithm settings and **Write removed stack** are visible and locked. They match the v4 batch in this repository and cannot be changed in this release. The large `*_removed_v4.tif` stack is not written.

## What each channel receives

Next to the raw stack:

```text
DATA/ChanA/defringe_v4/
  ChanA_stk_defringed_v4.tif    cleaned stack, same frame count and dtype as the raw TIFF
  per_frame.csv                 one row per frame (lines, alpha, removed RMS, agreement)
  families.json                 run summary, shape, shutter, catalog prior
  mask_recipe.json              which lines were applied on each frame
  mask_patterns.npz             sparse FFT masks, for replay rather than for suite2p
  overview.pdf                  short report for that stack
  suite2p_handoff.json          where suite2p should read
```

ChanB gets the same set under `DATA/ChanB/defringe_v4/`.

A folder counts as finished only when the cleaned TIFF, `per_frame.csv`, `mask_patterns.npz`, `mask_recipe.json`, and `families.json` are all present. A run that stops halfway is started again from the beginning of that stack. The next **Start batch** on the same root continues with whatever is not finished.

A run log is written under `<data root>/.defringe_v4_runs/`, including `latest.log` and a timestamped `progress.txt`.

## Handing the result to suite2p

Use the cleaned TIFF named in `suite2p_handoff.json`. That file is one channel, with `nchannels` set to 1.

Run ChanA and ChanB as two suite2p jobs. Do not drop both cleaned TIFFs into one suite2p data folder with `nchannels` set to 2. Suite2p would read all of one channel and then all of the other, which is not an interleaved two-channel recording.

The other files in `defringe_v4` are the record of what was removed. Suite2p does not need them.
