import { expect, test } from "@playwright/test";

test("wakes up next to a hidden post and leaves without contact", async ({ page }) => {
  await page.goto("/?scenario=wake_pillar_front");
  const start = page.getByTestId("start");
  await expect(start).toBeEnabled();
  await expect(page.getByTestId("scenario")).toHaveValue("wake_pillar_front");
  await start.click();
  const banner = page.getByTestId("state-banner");
  await expect(banner).toHaveAttribute("data-state", /.+/, { timeout: 15_000 });
  await page.getByTestId("speed").selectOption("4");
  // The cold-start panel shows what the parked map and cameras can vouch for.
  await expect(page.getByTestId("cold-start")).toBeVisible({ timeout: 15_000 });
  await expect(page.getByTestId("cold-start")).toContainText("parked map");
  // Either it leaves the spot, or it hands back and says where to look.
  await expect(banner).toHaveAttribute("data-state", /^(DEPARTED|HANDBACK)$/, {
    timeout: 120_000,
  });
  const state = await banner.getAttribute("data-state");
  if (state === "HANDBACK") {
    await expect(banner).toContainText("check for low objects");
  }
  await expect(page.getByTestId("contacts")).toHaveText("0");
});
