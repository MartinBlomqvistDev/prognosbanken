// Fires the daily GitHub workflow on the minute. GitHub's own cron on this
// repository has run five to seven hours late, which puts the issue job after
// the auction's gate closure; a Cloudflare cron trigger does not drift. The
// morning job is dispatched twice: the second run does nothing when the first
// left a forecast, and is the second chance when anything stopped it.
// Deploy from this folder with `npx wrangler deploy`; the token is a Worker
// secret named GITHUB_TOKEN, a fine-grained token with Actions read and write
// on this one repository.

const REPO = "MartinBlomqvistDev/prognosbanken";
const WORKFLOW = "daily.yml";

export default {
  async scheduled(event, env) {
    const job = event.cron.startsWith("45 13") ? "score" : "issue";
    const response = await fetch(
      `https://api.github.com/repos/${REPO}/actions/workflows/${WORKFLOW}/dispatches`,
      {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.GITHUB_TOKEN}`,
          Accept: "application/vnd.github+json",
          "X-GitHub-Api-Version": "2022-11-28",
          "User-Agent": "prognosbanken-trigger",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ ref: "main", inputs: { job } }),
      },
    );
    if (response.status !== 204) {
      throw new Error(`dispatch ${job} failed: ${response.status} ${await response.text()}`);
    }
    console.log(`dispatched ${job} at ${new Date().toISOString()}`);
  },
};
