import http from 'k6/http';
import { check, sleep, group } from 'k6';
import { Rate, Trend, Counter } from 'k6/metrics';

// Custom metrics
const errorRate = new Rate('errors');
const predictionLatency = new Trend('prediction_latency');
const healthCheckLatency = new Trend('health_check_latency');
const requestsTotal = new Counter('requests_total');

// Test configuration
export const options = {
  stages: [
    // Ramp up
    { duration: '30s', target: 10 },
    { duration: '1m', target: 50 },
    { duration: '2m', target: 100 },
    { duration: '1m', target: 200 },
    // Stress
    { duration: '2m', target: 300 },
    { duration: '1m', target: 500 },
    // Spike
    { duration: '30s', target: 1000 },
    // Recovery
    { duration: '1m', target: 50 },
    { duration: '30s', target: 0 },
  ],
  thresholds: {
    http_req_duration: ['p(95)<500', 'p(99)<1000'],
    http_req_failed: ['rate<0.01'],
    errors: ['rate<0.05'],
    prediction_latency: ['p(95)<300'],
    health_check_latency: ['p(99)<100'],
  },
  // Export results
  summaryTrendStats: ['avg', 'min', 'med', 'max', 'p(90)', 'p(95)', 'p(99)', 'p(99.9)'],
};

// Base URL - override with: k6 run -e BASE_URL=https://your-app.com load-test.js
const BASE_URL = __ENV.BASE_URL || 'http://localhost:8000';

// Generate realistic test features
function generateFeatures(numFeatures = 20) {
  const features = [];
  for (let i = 0; i < numFeatures; i++) {
    features.push(Math.random() * 100);
  }
  return features;
}

// Test data
const singlePrediction = { features: [generateFeatures()] };
const batchPrediction = { features: Array.from({ length: 10 }, () => generateFeatures()) };

export function setup() {
  // Verify service is up
  const res = http.get(`${BASE_URL}/health`);
  check(res, { 'setup: health check ok': (r) => r.status === 200 });
  return { baseUrl: BASE_URL };
}

export default function (data) {
  const baseUrl = data.baseUrl;

  group('Health Checks', () => {
    const healthStart = new Date();
    const healthRes = http.get(`${baseUrl}/health`);
    healthCheckLatency.add(new Date() - healthStart);
    requestsTotal.add(1);

    const healthOk = check(healthRes, {
      'health: status 200': (r) => r.status === 200,
      'health: model loaded': (r) => r.json().model_loaded === true,
      'health: response time < 100ms': (r) => r.timings.duration < 100,
    });
    errorRate.add(!healthOk);

    sleep(0.1);
  });

  group('Readiness Check', () => {
    const readyRes = http.get(`${baseUrl}/ready`);
    requestsTotal.add(1);
    check(readyRes, {
      'ready: status 200': (r) => r.status === 200,
    });
    errorRate.add(readyRes.status !== 200);

    sleep(0.1);
  });

  group('Single Prediction', () => {
    const predStart = new Date();
    const predRes = http.post(
      `${baseUrl}/predict_single`,
      JSON.stringify(singlePrediction.features),
      { headers: { 'Content-Type': 'application/json' } }
    );
    predictionLatency.add(new Date() - predStart);
    requestsTotal.add(1);

    const predOk = check(predRes, {
      'predict_single: status 200': (r) => r.status === 200,
      'predict_single: has predictions': (r) => r.json().predictions && r.json().predictions.length > 0,
      'predict_single: latency < 300ms': (r) => r.timings.duration < 300,
    });
    errorRate.add(!predOk);

    sleep(0.2);
  });

  group('Batch Prediction', () => {
    const batchStart = new Date();
    const batchRes = http.post(
      `${baseUrl}/predict`,
      JSON.stringify(batchPrediction),
      { headers: { 'Content-Type': 'application/json' } }
    );
    predictionLatency.add(new Date() - batchStart);
    requestsTotal.add(1);

    const batchOk = check(batchRes, {
      'predict: status 200': (r) => r.status === 200,
      'predict: correct batch size': (r) => r.json().predictions && r.json().predictions.length === 10,
      'predict: latency < 500ms': (r) => r.timings.duration < 500,
    });
    errorRate.add(!batchOk);

    sleep(0.3);
  });

  group('Model Info', () => {
    const infoRes = http.get(`${baseUrl}/model/info`);
    requestsTotal.add(1);
    check(infoRes, {
      'model_info: status 200': (r) => r.status === 200,
      'model_info: has version': (r) => r.json().model_version !== undefined,
    });
    errorRate.add(infoRes.status !== 200);

    sleep(0.1);
  });

  // Small delay between iterations
  sleep(Math.random() * 0.5 + 0.1);
}

export function teardown(data) {
  console.log('Load test completed');
  console.log(`Base URL: ${data.baseUrl}`);
}

// Handle different HTTP methods
export function handleSummary(data) {
  return {
    'stdout': textSummary(data, { indent: ' ', enableColors: true }),
    'load-test-report.html': htmlReport(data),
    'load-test-report.json': JSON.stringify(data, null, 2),
  };
}

function textSummary(data, options) {
  // Simple text summary for console
  let output = '\n=== Load Test Summary ===\n';
  for (const [metric, values] of Object.entries(data.metrics)) {
    if (values.values) {
      output += `${metric}: avg=${values.values.avg?.toFixed(2)} p95=${values.values['p(95)']?.toFixed(2)} p99=${values.values['p(99)']?.toFixed(2)}\n`;
    }
  }
  return output;
}

function htmlReport(data) {
  // Generate HTML report
  const html = `
<!DOCTYPE html>
<html>
<head>
  <title>k6 Load Test Report</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }
    .container { max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
    h1 { color: #333; border-bottom: 2px solid #4CAF50; padding-bottom: 10px; }
    h2 { color: #555; margin-top: 30px; }
    .metric-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; margin: 20px 0; }
    .metric-card { background: #f8f9fa; padding: 20px; border-radius: 8px; border-left: 4px solid #4CAF50; }
    .metric-card.warning { border-left-color: #ff9800; }
    .metric-card.error { border-left-color: #f44336; }
    .metric-name { font-weight: bold; color: #333; margin-bottom: 10px; }
    .metric-value { font-size: 24px; color: #666; }
    .threshold { font-size: 12px; color: #999; margin-top: 5px; }
    table { width: 100%; border-collapse: collapse; margin: 20px 0; }
    th, td { padding: 12px; text-align: left; border-bottom: 1px solid #eee; }
    th { background: #f8f9fa; font-weight: 600; }
    .pass { color: #4CAF50; }
    .fail { color: #f44336; }
    pre { background: #f5f5f5; padding: 15px; border-radius: 4px; overflow-x: auto; }
  </style>
</head>
<body>
  <div class="container">
    <h1>📊 k6 Load Test Report</h1>
    <p><strong>Test Date:</strong> ${new Date().toISOString()}</p>
    <p><strong>Target:</strong> ${BASE_URL}</p>

    <h2>📈 Key Metrics</h2>
    <div class="metric-grid">
      ${Object.entries(data.metrics).map(([name, metric]) => {
        if (!metric.values) return '';
        const avg = metric.values.avg?.toFixed(2) || 'N/A';
        const p95 = metric.values['p(95)']?.toFixed(2) || 'N/A';
        const p99 = metric.values['p(99)']?.toFixed(2) || 'N/A';
        const max = metric.values.max?.toFixed(2) || 'N/A';
        const unit = getUnit(name);
        return `
        <div class="metric-card">
          <div class="metric-name">${name}</div>
          <div class="metric-value">${avg} ${unit}</div>
          <div class="threshold">p95: ${p95} | p99: ${p99} | max: ${max}</div>
        </div>`;
      }).join('')}
    </div>

    <h2>✅ Threshold Results</h2>
    <table>
      <thead>
        <tr><th>Threshold</th><th>Result</th></tr>
      </thead>
      <tbody>
        ${Object.entries(data.thresholds).map(([name, threshold]) => `
        <tr>
          <td>${name}</td>
          <td class="${threshold.ok ? 'pass' : 'fail'}">${threshold.ok ? '✅ PASS' : '❌ FAIL'}</td>
        </tr>
        `).join('')}
      </tbody>
    </table>

    <h2>📋 Test Configuration</h2>
    <pre>${JSON.stringify(options, null, 2)}</pre>

    <h2>🔍 Full Metrics Data</h2>
    <pre>${JSON.stringify(data.metrics, null, 2)}</pre>
  </div>
</body>
</html>`;
  return html;
}

function getUnit(name) {
  if (name.includes('duration') || name.includes('latency')) return 'ms';
  if (name.includes('rate') || name.includes('req')) return 'req/s';
  if (name.includes('size') || name.includes('bytes')) return 'bytes';
  return '';
}