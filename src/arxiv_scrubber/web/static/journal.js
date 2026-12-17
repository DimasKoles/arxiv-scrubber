// Keep the previous rows on a rejected period: swap the 422 response, which carries them and the message.
document.body.addEventListener('htmx:beforeSwap', (event) => {
  if (event.detail.xhr.status === 422 && event.detail.target.id === 'journal-body') {
    event.detail.shouldSwap = true;
  }
});
document.body.addEventListener('htmx:beforeRequest', (event) => {
  const rows = document.getElementById('journal-rows');
  if (rows && event.detail.target.id === 'journal-body') rows.setAttribute('aria-busy', 'true');
});
