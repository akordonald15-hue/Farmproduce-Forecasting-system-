import { chromium } from "playwright";
import fs from "node:fs/promises";
import path from "node:path";

const BASE_URL = process.env.FRONTEND_URL || "http://127.0.0.1:5173";
const outDir = path.resolve("..", "outputs", "testing");
const screenshotDir = path.resolve("..", "screenshots", "chapter4");

await fs.mkdir(outDir, { recursive: true });
await fs.mkdir(screenshotDir, { recursive: true });

const results = [];
const consoleErrors = [];
const pageErrors = [];

function record(testCase, expected, actual, passed, notes = "") {
  results.push({
    test_case: testCase,
    expected,
    actual,
    status: passed ? "Pass" : "Fail",
    notes,
  });
}

async function screenshot(page, name) {
  const file = path.join(screenshotDir, `${name}.png`);
  await page.screenshot({ path: file, fullPage: true });
  return file;
}

async function clickNav(page, label) {
  await page.getByRole("button", { name: label }).click();
  await page.waitForTimeout(500);
}

const chromePath = process.env.PLAYWRIGHT_CHROME_PATH || "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const launchOptions = process.platform === "win32"
  ? { executablePath: chromePath, channel: undefined }
  : {};
const browser = await chromium.launch(launchOptions);
const page = await browser.newPage({ viewport: { width: 1440, height: 950 } });

page.on("console", (message) => {
  if (message.type() === "error") {
    consoleErrors.push(message.text());
  }
});
page.on("pageerror", (error) => {
  pageErrors.push(error.message);
});

try {
  await page.goto(BASE_URL, { waitUntil: "networkidle", timeout: 60000 });

  record(
    "Frontend loads dashboard",
    "Dashboard page renders title, summary cards, and comparison table",
    "Dashboard title and summary content visible",
    await page.getByText("Farm Produce Price Forecasting System").isVisible()
      && await page.getByText("Recommended Model").isVisible()
      && await page.getByText("Overall Model Comparison").isVisible(),
  );
  await screenshot(page, "01-dashboard");

  await clickNav(page, "Forecast");
  record(
    "Forecast page loads",
    "Forecast controls and empty result state are visible",
    "Forecast controls visible",
    await page.getByRole("heading", { name: "Generate Forecast" }).isVisible()
      && await page.getByText("Forecast Result").isVisible()
      && await page.getByRole("button", { name: "Generate forecast" }).isVisible(),
  );

  const forecastChecks = [];
  for (const commodity of ["maize", "onions", "tomatoes"]) {
    await page.locator("select").nth(0).selectOption(commodity);
    await page.locator("select").nth(1).selectOption("3");
    await page.locator("select").nth(2).selectOption("ARIMA");
    await page.getByRole("button", { name: "Generate forecast" }).click();
    await page.waitForSelector("table tbody tr", { timeout: 120000 });
    await page.waitForTimeout(500);

    const tableRows = await page.locator("table tbody tr").count();
    const svgCount = await page.locator("svg.recharts-surface").count();
    const priceCells = await page.locator("table tbody tr td:nth-child(2)").allTextContents();
    const hasPrices = priceCells.length >= 3 && priceCells.slice(0, 3).every((value) => value.trim().length > 0);
    const passed = tableRows >= 3 && svgCount >= 1 && hasPrices;
    forecastChecks.push({ commodity, tableRows, svgCount, hasPrices, passed });
    record(
      `Frontend ${commodity} forecast chart and table`,
      "Forecast result chart appears and table contains at least three forecast rows",
      `rows=${tableRows}, charts=${svgCount}`,
      passed,
      "Generated from the React Forecast page using ARIMA.",
    );
    await screenshot(page, `02-forecast-${commodity}`);
  }

  await clickNav(page, "Historical Trends");
  record(
    "Historical Trends page loads",
    "Historical price chart and commodity filter are visible",
    "Historical chart checked",
    await page.getByRole("heading", { name: "Historical Price Trends" }).isVisible()
      && (await page.locator("svg.recharts-surface").count()) >= 1,
  );
  await screenshot(page, "03-historical-trends");

  await clickNav(page, "Model Performance");
  record(
    "Model Performance page loads",
    "ARIMA, LSTM, Informer comparison charts and table are visible",
    "Performance view checked",
    await page.getByRole("heading", { name: "Model Performance Metrics" }).isVisible()
      && await page.getByRole("heading", { name: "Best Models" }).isVisible()
      && (await page.locator("table tbody tr").count()) >= 3,
  );
  await screenshot(page, "04-model-performance");

  await clickNav(page, "Prediction History");
  await page.waitForTimeout(1000);
  const historyRows = await page.locator("table tbody tr").count();
  record(
    "Prediction History page loads saved forecasts",
    "History table shows generated forecasts",
    `history rows=${historyRows}`,
    await page.getByRole("heading", { name: "Prediction History" }).isVisible() && historyRows >= 3,
    "Confirms forecasts generated in the UI were saved and retrieved.",
  );
  await screenshot(page, "05-prediction-history");

  record(
    "Browser console error check",
    "No console errors or uncaught page errors",
    `consoleErrors=${consoleErrors.length}, pageErrors=${pageErrors.length}`,
    consoleErrors.length === 0 && pageErrors.length === 0,
    [...consoleErrors, ...pageErrors].slice(0, 5).join(" | "),
  );

  const artifact = {
    generated_at: new Date().toISOString(),
    frontend_url: BASE_URL,
    results,
    forecast_checks: forecastChecks,
    console_errors: consoleErrors,
    page_errors: pageErrors,
    screenshots_dir: screenshotDir,
    summary: {
      total: results.length,
      passed: results.filter((item) => item.status === "Pass").length,
      failed: results.filter((item) => item.status === "Fail").length,
    },
  };
  await fs.writeFile(path.join(outDir, "frontend_test_results.json"), JSON.stringify(artifact, null, 2));
  await browser.close();
  process.exit(artifact.summary.failed ? 1 : 0);
} catch (error) {
  record("Frontend E2E runner", "Browser test completes", error.message, false);
  const artifact = {
    generated_at: new Date().toISOString(),
    frontend_url: BASE_URL,
    results,
    console_errors: consoleErrors,
    page_errors: pageErrors,
    screenshots_dir: screenshotDir,
    summary: {
      total: results.length,
      passed: results.filter((item) => item.status === "Pass").length,
      failed: results.filter((item) => item.status === "Fail").length,
    },
  };
  await fs.writeFile(path.join(outDir, "frontend_test_results.json"), JSON.stringify(artifact, null, 2));
  await browser.close();
  console.error(error);
  process.exit(1);
}
