async function generate() {
  const status = document.getElementById('status');
  const prompt = document.getElementById('prompt').value.trim();
  const negative = document.getElementById('negative').value.trim();
  const aspect = document.getElementById('aspect').value;
  const performance = document.getElementById('performance').value;
  const sampler = document.getElementById('sampler').value;
  const count = parseInt(document.getElementById('count').value || '1', 10);
  const gallery = document.getElementById('gallery');
  gallery.innerHTML = '';
  status.textContent = 'Generating…';
  try {
    const res = await fetch('/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        prompt,
        negative_prompt: negative,
        aspect_ratio: aspect,
        performance,
        sampler,
        scheduler: undefined,
        image_number: count,
        return_images: true
      })
    });
    const data = await res.json();
    if (data.images && Array.isArray(data.images)) {
      for (const src of data.images) {
        const img = document.createElement('img');
        img.src = src;
        gallery.appendChild(img);
      }
      status.textContent = `Done (${data.count})`;
    } else if (data.paths) {
      status.textContent = `Saved ${data.count} files`;
    } else {
      status.textContent = 'No output';
    }
  } catch (e) {
    console.error(e);
    status.textContent = 'Error';
  }
}

document.getElementById('generate').addEventListener('click', generate);

