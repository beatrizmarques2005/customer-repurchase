export default function ({ data, parentElement }) {
  const viewport = parentElement.querySelector('.viewport');
  const code = parentElement.querySelector('.code');
  const copy = parentElement.querySelector('.copy');
  const status = parentElement.querySelector('.copy-status');
  const storageKey = `repurchase:report-code:${data.key}`;

  function readPreference(name, fallback) {
    try {
      return JSON.parse(sessionStorage.getItem(`${storageKey}:${name}`)) ?? fallback;
    } catch {
      return fallback;
    }
  }

  function savePreference(name, value) {
    try {
      sessionStorage.setItem(`${storageKey}:${name}`, JSON.stringify(value));
    } catch {
      // The panel remains usable if browser storage is disabled.
    }
  }

  const collapsed = new Set(readPreference('folds', []));
  const folds = new Map(data.folds.map(fold => [fold.start, fold]));
  const fragment = document.createDocumentFragment();
  const rows = data.lines.map((line, index) => {
    const row = document.createElement('div');
    row.className = 'line';
    const fold = folds.get(index);
    let button;
    let path;

    if (fold) {
      path = JSON.stringify(fold.path);
      button = document.createElement('button');
      button.type = 'button';
      button.className = 'fold';
      button.onclick = () => {
        if (collapsed.has(path)) collapsed.delete(path);
        else collapsed.add(path);
        savePreference('folds', [...collapsed]);
        applyFolds();
      };
      row.append(button);
    }
    for (const [part, kind] of line) {
      if (kind) {
        const span = document.createElement('span');
        span.className = `token ${kind}`;
        span.textContent = part;
        row.append(span);
      } else {
        row.append(part);
      }
    }
    fragment.append(row);
    return { row, button, fold, path };
  });

  function applyFolds() {
    let hiddenUntil = 0;
    rows.forEach(({ row, button, fold, path }, index) => {
      row.hidden = index < hiddenUntil;
      if (!button) return;
      const closed = collapsed.has(path);
      if (closed) hiddenUntil = Math.max(hiddenUntil, fold.end);
      button.setAttribute('aria-expanded', String(!closed));
      button.setAttribute('aria-label', `${closed ? data.expand : data.collapse} ${fold.path.join('.')}`);
      button.title = button.getAttribute('aria-label');
      row.classList.toggle('collapsed', closed);
    });
  }

  applyFolds();
  code.replaceChildren(fragment);
  code.classList.toggle('has-folds', folds.size > 0);

  copy.textContent = data.copy;
  status.textContent = '';
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(data.source);
      status.textContent = data.copied;
    } catch {
      status.textContent = data.copyError;
    }
  };

  viewport.setAttribute('aria-label', data.label);
  viewport.title = data.resize;
  viewport.style.height = `${readPreference('height', data.height)}px`;
  const observer = new ResizeObserver(() => {
    if (viewport.offsetHeight > 0) savePreference('height', viewport.offsetHeight);
  });
  observer.observe(viewport);
  return () => observer.disconnect();
}
