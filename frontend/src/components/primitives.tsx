import type { ReactNode } from 'react';
import { LABEL_TEXT, type Label } from '../lib/sentiment';

export function SentimentLabel({ label }: { label: Label }) {
  return (
    <span className="label" data-label={label}>
      {LABEL_TEXT[label]}
    </span>
  );
}

export function Notice({
  title,
  children,
  tone = 'info',
  actions,
}: {
  title: string;
  children?: ReactNode;
  tone?: 'info' | 'error';
  actions?: ReactNode;
}) {
  return (
    <div
      className={tone === 'error' ? 'notice notice--error' : 'notice'}
      role={tone === 'error' ? 'alert' : undefined}
    >
      <h3>{title}</h3>
      {children ? <p>{children}</p> : null}
      {actions ? <div className="notice__actions">{actions}</div> : null}
    </div>
  );
}

export function Skeleton({ height, width = '100%' }: { height: number; width?: number | string }) {
  return <div className="skeleton" style={{ height, width }} aria-hidden="true" />;
}
