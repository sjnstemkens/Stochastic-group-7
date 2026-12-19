# Can EEG distinguish eyes-open and eyes-closed states?

**Research question:** How reliably can we classify short EEG windows as eyes open or eyes closed using the frequency content of a single posterior electrode?

Alpha power typically increases when people close their eyes. For classification, the important question is how much the two conditions overlap from window to window. A difference in average power can coexist with substantial overlap, especially across participants.

## Evidence from classification studies

- **Testing on new participants.** A 2023 study reported a best accuracy of **99.6%** when the same participants contributed windows to both training and testing. When the researchers tested on participants excluded from training, the best accuracy fell to **64.9%**. To measure how well a detector generalizes to new people, keep all windows from each participant in the same split. [Assessment of Model Accuracy in Eyes Open and Closed EEG Data](https://pmc.ncbi.nlm.nih.gov/articles/PMC9854523/)
- **Results on our PhysioNet dataset.** Matic (2026) reported **67.19%** mean accuracy with a support vector machine using Welch power spectra from five sensorimotor electrodes (C3, Cz, C4, CP3 and CP4). The study split windows across five folds, so participants could appear in both training and testing. Our proposed single-electrode experiment uses a different scalp location and needs its own accuracy estimate. [Cepstral Features for EEG Classification, SCORES student symposium, Table 1](https://www.scores.si/assets/pdf/scores2026.pdf#page=79)

## What changes in the EEG?

- **Spectral power and scalp location.** Barry et al. (2007) found that opening the eyes reduced average power in the delta, theta, alpha and beta bands. The spatial patterns also varied by frequency band. This gives us a reason to compare electrodes and inspect the full spectrum alongside alpha power. [EEG differences between eyes-closed and eyes-open resting conditions](https://pubmed.ncbi.nlm.nih.gov/17911042/)
- **Detecting the response to eye closure.** Kirkup et al. (1998) compared three real-time methods in 15 participants. Power spectrum analysis detected the onset of increased alpha activity quickly, with few false positives during eyes-open periods. The event they detected was the EEG response following eye closure. [Three methods compared for detecting the onset of alpha wave synchronization following eye closure](https://pubmed.ncbi.nlm.nih.gov/9626686/)
- **Estimating alpha power.** Smulders et al. (2018) analysed recordings from 87 participants. Applying a logarithm to each window’s alpha power before averaging improved sensitivity to the difference between conditions. We can compare raw and log-transformed power distributions to see how much large values influence our estimates. [Single-trial log transformation is optimal in frequency analysis of resting EEG alpha](https://pmc.ncbi.nlm.nih.gov/articles/PMC6221126/)

## What we can test with our recordings

The dataset contains 64-channel EEG sampled at 160 Hz from 109 participants. Each participant has two separate baseline runs of about one minute each. **R01 is eyes open** and **R02 is eyes closed**. These labels support classification of windows from each run. Measuring the delay between eyelid closure and the EEG response would require a recording with timestamped transitions. [PhysioNet EEG Motor Movement/Imagery Dataset, version 1.0.0](https://physionet.org/content/eegmmidb/1.0.0/)

Start with one participant at Oz and compare equal-length windows from both runs. Repeat at O1 and O2 to check how electrode choice affects the result. For a test across participants, choose the classification threshold using training participants only and report accuracy on held-out participants.

## Proposed analysis by course topic

| Course topic | Question to investigate |
| --- | --- |
| Stochastic characterization | How stable are the mean and variance across windows within each condition? |
| Correlation and spectral analysis | Do the autocorrelation and Welch power spectrum show a stronger 8–13 Hz rhythm with eyes closed? |
| Linear filtering and ARMA models | Can an ARMA model reproduce the alpha peak, and does its residual autocorrelation suggest missing structure? |
| Estimation | How much do the alpha-power distributions overlap, and how accurately does a threshold separate them? |
| Optimal and Kalman filtering | Does smoothing successive alpha-power estimates improve classification on held-out recordings? |

[Assignment description](Assignment_description.md) · [Analysis notebook](../Course_tools/final.ipynb)
