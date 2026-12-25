import type { Metadata } from 'next';
import { Instrument_Serif, Hanken_Grotesk, IBM_Plex_Mono } from 'next/font/google';
import './globals.css';
import Navbar from './components/Navbar';

const display = Instrument_Serif({ subsets: ['latin'], weight: '400', style: ['normal', 'italic'], variable: '--font-display' });
const sans = Hanken_Grotesk({ subsets: ['latin'], variable: '--font-sans' });
const mono = IBM_Plex_Mono({ subsets: ['latin'], weight: ['400', '500'], variable: '--font-mono' });

export const viewport = { themeColor: '#e9ece6' };

export const metadata: Metadata = {
  title: 'PULSE - PPG Heart-Rate Estimation with Uncertainty',
  description:
    'PULSE: PPG-based Uncertainty-aware Learning for Signal Estimation. PPG to STFT spectrograms, a CNN-BiLSTM-Attention model, and conformal prediction intervals.',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${display.variable} ${sans.variable} ${mono.variable}`}>
      <body className="min-h-screen antialiased">
        <a
          href="#main"
          className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-[60] focus:bg-ink focus:px-3 focus:py-2 focus:text-paper"
        >
          Skip to content
        </a>
        <Navbar />
        <main id="main" className="pt-20">
          {children}
        </main>
        <footer className="mt-24 border-t border-ink">
          <div className="mx-auto flex max-w-6xl flex-col gap-4 px-5 py-8 sm:flex-row sm:items-end sm:justify-between">
            <div>
              <p className="font-display text-3xl leading-none">PULSE</p>
              <p className="label-mono mt-2">PPG-based Uncertainty-aware Learning for Signal Estimation</p>
            </div>
            <p className="label-mono">University of Southampton MSc AI dissertation</p>
          </div>
        </footer>
      </body>
    </html>
  );
}
