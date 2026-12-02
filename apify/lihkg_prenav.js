[
    async ({ page }) => {
        page.__caught = [];
        page.on('response', async (r) => {
            try {
                const url = r.url();
                if (!url.includes('/api_v2/thread/')) return;
                const json = await r.json();
                if (json && json.success === 1) page.__caught.push({ url, json });
            } catch (e) { /* non-JSON or aborted */ }
        });
    },
]
