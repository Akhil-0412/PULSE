'use client';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { clsx } from 'clsx';

const NAV = [
  { name: 'Overview', href: '/' },
  { name: 'Process', href: '/process' },
  { name: 'Architecture', href: '/architecture' },
  { name: 'Dashboard', href: '/dashboard' },
];

export default function Navbar() {
  const pathname = usePathname();
  return (
    <header className="fixed inset-x-0 top-0 z-50 px-3 pt-3">
      <nav
        aria-label="Primary"
        className="glass mx-auto flex max-w-6xl items-center justify-between gap-3 px-3 py-1 sm:px-4"
      >
        <Link href="/" className="flex min-h-11 items-center gap-2.5" aria-label="PULSE home">
          <svg width="30" height="16" viewBox="0 0 30 16" aria-hidden="true" className="text-signal">
            <path d="M0 9h8l2-6 4 12 3-9 2 3h11" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" strokeLinecap="round" />
          </svg>
          <span className="hidden font-mono text-[0.95rem] sm:inline font-medium tracking-[0.18em]">PULSE</span>
        </Link>
        <ul className="flex items-center gap-0.5">
          {NAV.map((item) => {
            const active = pathname === item.href;
            return (
              <li key={item.href}>
                <Link
                  href={item.href}
                  aria-current={active ? 'page' : undefined}
                  className={clsx(
                    'relative flex min-h-11 items-center px-2 text-[0.82rem] transition-colors sm:px-3.5 sm:text-sm',
                    active ? 'text-ink' : 'text-graphite hover:text-ink'
                  )}
                >
                  {item.name}
                  <span
                    aria-hidden="true"
                    className={clsx(
                      'absolute inset-x-2 -bottom-px h-0.5 origin-left bg-signal transition-transform duration-300 sm:inset-x-3.5',
                      active ? 'scale-x-100' : 'scale-x-0'
                    )}
                  />
                </Link>
              </li>
            );
          })}
        </ul>
      </nav>
    </header>
  );
}
