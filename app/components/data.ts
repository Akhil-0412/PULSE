export const PHASES = [
  { phase: 1, name: 'TransPPG', arch: 'Transformer encoder', mae: 11.11, params: '~3.2M', delta: 'Baseline' },
  { phase: 2, name: 'ResNet-1D', arch: '4 residual blocks', mae: 5.93, params: '~2.0M', delta: '47% lower' },
  { phase: 3, name: 'AttentionCNNLSTM', arch: 'CNN + BiLSTM + attention', mae: 5.4, params: '~1.5M', delta: '51% lower' },
];


// Per-subject MAE (BPM), status label and interval coverage (%), ranked by MAE.
export const SUBJECTS_RESNET = [
    { id: 'S16', mae: 1.29, status: 'Perfect', coverage: 100 },
    { id: 'S22', mae: 1.59, status: 'Perfect', coverage: 89.9 },
    { id: 'S4', mae: 1.72, status: 'Perfect', coverage: 79.8 },
    { id: 'S3', mae: 2.16, status: 'Strong', coverage: 92.7 },
    { id: 'S5', mae: 2.24, status: 'Strong', coverage: 95.7 },
    { id: 'S17', mae: 2.49, status: 'Strong', coverage: 94.9 },
    { id: 'S20', mae: 2.62, status: 'Strong', coverage: 100 },
    { id: 'S21', mae: 2.76, status: 'Strong', coverage: 98.3 },
    { id: 'S13', mae: 2.89, status: 'Strong', coverage: 94.9 },
    { id: 'S18', mae: 3.58, status: 'Good', coverage: 85.0 },
    { id: 'S1', mae: 3.58, status: 'Good', coverage: 100 },
    { id: 'S11', mae: 4.50, status: 'Good', coverage: 89.9 },
    { id: 'S7', mae: 4.73, status: 'Good', coverage: 78.2 },
    { id: 'S8', mae: 4.73, status: 'Good', coverage: 96.3 },
    { id: 'S6', mae: 4.98, status: 'Fair', coverage: 40.9 },
    { id: 'S12', mae: 5.23, status: 'Fair', coverage: 89.0 },
    { id: 'S15', mae: 5.46, status: 'Fair', coverage: 89.3 },
    { id: 'S10', mae: 6.29, status: 'Fair', coverage: 79.7 },
    { id: 'S19', mae: 6.96, status: 'Poor', coverage: 55.4 },
    { id: 'S9', mae: 11.84, status: 'Bad', coverage: 70.1 },
    { id: 'S14', mae: 16.15, status: 'Outlier', coverage: 2.2 },
    { id: 'S2', mae: 32.61, status: 'Outlier', coverage: 2.1 },
];

export const SUBJECTS_HYBRID = [
    { id: 'S1', mae: 1.00, status: 'Perfect', coverage: 100 },
    { id: 'S3', mae: 1.08, status: 'Perfect', coverage: 97.5 },
    { id: 'S5', mae: 1.10, status: 'Perfect', coverage: 98.7 },
    { id: 'S4', mae: 1.95, status: 'Perfect', coverage: 50.8 },
    { id: 'S20', mae: 2.06, status: 'Perfect', coverage: 100 },
    { id: 'S17', mae: 2.15, status: 'Strong', coverage: 96.0 },
    { id: 'S22', mae: 2.15, status: 'Strong', coverage: 92.7 },
    { id: 'S12', mae: 2.41, status: 'Strong', coverage: 100 },
    { id: 'S18', mae: 2.45, status: 'Strong', coverage: 94.4 },
    { id: 'S6', mae: 2.53, status: 'Strong', coverage: 73.3 },
    { id: 'S21', mae: 2.68, status: 'Strong', coverage: 99.2 },
    { id: 'S16', mae: 3.15, status: 'Good', coverage: 99.2 },
    { id: 'S13', mae: 3.25, status: 'Good', coverage: 81.6 },
    { id: 'S10', mae: 3.46, status: 'Good', coverage: 91.5 },
    { id: 'S15', mae: 3.64, status: 'Good', coverage: 100 },
    { id: 'S8', mae: 3.94, status: 'Good', coverage: 73.5 },
    { id: 'S7', mae: 4.27, status: 'Good', coverage: 83.2 },
    { id: 'S19', mae: 6.00, status: 'Fair', coverage: 46.8 },
    { id: 'S11', mae: 6.59, status: 'Fair', coverage: 55.3 },
    { id: 'S14', mae: 11.30, status: 'Bad', coverage: 44.3 },
    { id: 'S9', mae: 12.24, status: 'Bad', coverage: 39.2 },
    { id: 'S2', mae: 39.31, status: 'Outlier', coverage: 0.0 },
];

