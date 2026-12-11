export const PHASES = [
  { phase: 1, name: 'TransPPG', arch: 'Transformer encoder', mae: 11.11, params: '~3.2M', delta: 'Baseline' },
  { phase: 2, name: 'ResNet-1D', arch: '4 residual blocks', mae: 5.93, params: '~2.0M', delta: '47% lower' },
  { phase: 3, name: 'AttentionCNNLSTM', arch: 'CNN + BiLSTM + attention', mae: 5.4, params: '~1.5M', delta: '51% lower' },
];

