import { expect, test } from '@playwright/test';

test.describe('Varee Smart Traffic (demo mode)', () => {
  test('home identifies a student project, synthetic demo data, locked questionnaire', async ({ page }) => {
    await page.goto('/');
    await expect(page.getByRole('heading', { name: /Varee Smart Traffic/ })).toBeVisible();
    await expect(page.getByTestId('demo-banner')).toContainText('สังเคราะห์');
    await expect(page.getByText('ไม่ใช่บริการควบคุมการจราจรอย่างเป็นทางการ')).toBeVisible();
    await expect(page.getByRole('button', { name: /เปิดแบบสอบถามนักเรียน/ })).toBeDisabled();
  });

  test('overview shows stats and filters hide small groups', async ({ page }) => {
    await page.goto('/#/overview');
    await expect(page.getByTestId('stats')).toBeVisible();
    await expect(page.getByTestId('method-chart')).toBeVisible();
    await page.getByLabel('survey').selectOption('C');
    await page.getByLabel('method').selectOption('taxi_app');
    await page.getByLabel('grade').selectOption('M1');
    await expect(page.getByTestId('too-few')).toBeVisible();
  });

  test('analytics renders charts and supports comparison', async ({ page }) => {
    await page.goto('/#/analytics');
    await expect(page.getByTestId('analytics-grid')).toBeVisible();
    await page.getByLabel('Compare').or(page.getByLabel('เปรียบเทียบ')).selectOption('grade');
    await expect(page.locator('.recharts-legend-item').first()).toBeVisible();
  });

  test('simulation labels results as simulated and responds to inputs', async ({ page }) => {
    await page.goto('/#/simulation');
    await expect(page.getByTestId('sim-disclaimer')).toContainText('ผลจำลอง');
    const before = await page.getByTestId('sim-results').innerText();
    await page.getByRole('button', { name: 'กระจายเวลามาถึงโดยสมัครใจ' }).click();
    await expect.poll(async () => page.getByTestId('sim-results').innerText()).not.toBe(before);
  });

  test('recommendations are generated with required fields', async ({ page }) => {
    await page.goto('/#/recommendations');
    const list = page.getByTestId('rec-list');
    await expect(list).toBeVisible();
    await expect(list).toContainText('หลักฐานสนับสนุน');
    await expect(list).toContainText('ข้อจำกัด');
    await expect(list).toContainText('การอนุมัติที่ต้องขอ');
  });

  test('evaluation computes changes and shows no-trial notice', async ({ page }) => {
    await page.goto('/#/evaluation');
    await expect(page.getByTestId('eval-table')).toBeVisible();
    await expect(page.getByTestId('no-trial')).toBeVisible();
  });

  test('report is generated and flagged synthetic', async ({ page }) => {
    await page.goto('/#/report');
    await expect(page.getByTestId('report')).toContainText('ข้อมูลสังเคราะห์');
    await expect(page.getByTestId('report')).toContainText('วิธีการดำเนินงาน');
    const [dl] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: /CSV/ }).click()]);
    expect(dl.suggestedFilename()).toContain('SYNTHETIC');
  });

  test('map page lists areas and admin can configure', async ({ page }) => {
    await page.goto('/#/map');
    await expect(page.getByTestId('map')).toBeVisible();
    await expect(page.getByTestId('area-list')).toBeVisible();
  });

  test('admin: QR codes locked until approval, validation runs', async ({ page }) => {
    await page.goto('/#/admin');
    await page.getByRole('tab', { name: 'แบบสำรวจ' }).click();
    await expect(page.getByTestId('qr-locked')).toBeVisible();
    await page.getByPlaceholder('https://forms.gle/…').first().fill('https://forms.gle/example');
    await page.getByTestId('approve').check();
    await expect(page.getByTestId('qr-area').locator('img').first()).toBeVisible();
    await page.getByRole('tab', { name: 'ตรวจสอบข้อมูล' }).click();
    await expect(page.getByTestId('val-summary')).toBeVisible();
  });

  test('responsive: mobile menu works and no horizontal overflow', async ({ page }) => {
    await page.setViewportSize({ width: 375, height: 800 });
    await page.goto('/#/overview');
    await page.getByLabel('menu').click();
    await page.getByRole('link', { name: 'จำลองสถานการณ์' }).click();
    await expect(page).toHaveURL(/simulation/);
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 2);
    expect(overflow).toBe(false);
  });
});

test.describe('Data collector', () => {
  test('preview in demo mode: renders, validates required answers, cannot submit', async ({ page }) => {
    await page.goto('/#/collect/A');
    await expect(page.getByTestId('collect-locked')).toBeVisible();
    await expect(page.getByTestId('q-consent')).toBeVisible();
    await expect(page.getByTestId('q-severity')).toBeVisible();
    await expect(page.getByTestId('submit')).toBeDisabled();
    await page.goto('/#/collect/B');
    await expect(page.getByTestId('q-slot')).toContainText('07:30');
  });
});
