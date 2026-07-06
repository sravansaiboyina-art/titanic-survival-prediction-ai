document.addEventListener('DOMContentLoaded', () => {
  const form = document.getElementById('predictionForm');
  const resultsPanel = document.getElementById('resultsPanel');

  if (!form || !resultsPanel) return;

  form.addEventListener('submit', () => {
    const loadingCard = document.createElement('div');
    loadingCard.className = 'result-card info';
    loadingCard.innerHTML = `
      <div class="result-icon">⏳</div>
      <div>
        <h3>Predicting...</h3>
        <p>Your results are being generated.</p>
      </div>
    `;
    resultsPanel.innerHTML = '';
    resultsPanel.appendChild(loadingCard);
  });
});
