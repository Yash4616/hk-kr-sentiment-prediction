// Page function for apify/playwright-scraper.
// LIHKG is a single-page app behind Cloudflare, so a real browser loads it and the
// site's own JSON API responses are captured (see lihkg_prenav.js).
//   CAT    : 財經台 thread list, scrolled until threads are older than the window.
//            Threads whose title mentions a tracked ticker or the HK market are
//            enqueued from their last page backwards.
//   THREAD : one page of replies (25 per page).
async function pageFunction(context) {
    const { page, request, log } = context;
    const ud = request.userData;
    const minEpoch = ud.minEpoch;
    const caught = () => (page.__caught || []);
    await page.waitForTimeout(4000);

    if (ud.label === 'CAT') {
        const seen = new Map();
        let oldest = Infinity;
        // the thread list is its own scroll container: wheel events must be over it
        const vp = page.viewportSize() || { width: 1280, height: 800 };
        await page.mouse.move(Math.min(400, vp.width / 3), vp.height / 2);
        let stale = 0;
        for (let s = 0; s <= ud.maxScrolls; s++) {
            const before = seen.size;
            for (const c of caught()) {
                if (!c.url.includes('/thread/category')) continue;
                for (const t of ((c.json.response || {}).items || [])) {
                    seen.set(t.thread_id, t);
                    oldest = Math.min(oldest, t.last_reply_time);
                }
            }
            if (oldest < minEpoch) break;
            stale = seen.size === before && s > 0 ? stale + 1 : 0;
            if (stale >= 4) break;
            await page.mouse.wheel(0, 5000);
            await page.keyboard.press('End').catch(() => {});
            await page.evaluate(() => {
                document.querySelectorAll('*').forEach((el) => {
                    if (el.scrollHeight > el.clientHeight + 200 && getComputedStyle(el).overflowY.match(/auto|scroll/)) {
                        el.scrollTop = el.scrollHeight;
                    }
                });
                window.scrollTo(0, document.body.scrollHeight);
            });
            await page.waitForTimeout(2000);
        }
        // The 財經台 list is never empty: nothing captured means the site's API calls were blocked or never
        // arrived. Fail (before enqueueing anything) so Apify retries instead of returning an empty source.
        if (seen.size === 0) {
            throw new Error(`lihkg cat: no thread-list JSON captured after ${ud.maxScrolls} scrolls `
                + `(blocked by Cloudflare / API not loaded?)`);
        }
        // the scroll loop ended (stale list or maxScrolls) before reaching the window start: threads
        // active in the oldest part of the window are missing; not an error, but make it visible
        if (oldest >= minEpoch) {
            log.warning(`lihkg cat: list stopped before the window start (oldest last_reply_time=${oldest}, `
                + `minEpoch=${minEpoch}, seen=${seen.size})`);
        }
        // priority: title names a tracked stock > HK market thread > busiest other finance threads
        const rank = (t) => {
            const title = t.title || '';
            if (ud.tickerTerms.some((w) => title.includes(w))) return 0;
            if (ud.marketTerms.some((w) => title.includes(w))) return 1;
            return 2;
        };
        const threads = [...seen.values()]
            .filter((t) => t.last_reply_time >= minEpoch)
            .sort((a, b) => rank(a) - rank(b) || (b.no_of_reply || 0) - (a.no_of_reply || 0))
            .slice(0, ud.maxThreads);
        for (const t of threads) {
            const lastPage = t.total_page || Math.max(1, Math.ceil(((t.no_of_reply || 0) + 1) / 25));
            await context.enqueueRequest({
                url: `https://lihkg.com/thread/${t.thread_id}/page/${lastPage}`,
                userData: { ...ud, label: 'THREAD', threadId: t.thread_id, title: t.title, pageNo: lastPage, depth: 0 },
            });
        }
        log.info(`lihkg cat: seen=${seen.size} relevant=${threads.length}`);
        return [...seen.values()]
            .filter((t) => t.create_time >= minEpoch)
            .map((t) => ({
                source: 'lihkg', kind: 'thread', post_id: `t${t.thread_id}`, thread_id: t.thread_id,
                title: t.title, text: t.title, ts: t.create_time, likes: t.like_count,
                dislikes: t.dislike_count, replies: t.no_of_reply,
                author_id: t.user ? String(t.user.user_id) : null,
                author: t.user_nickname || null,
                url: `https://lihkg.com/thread/${t.thread_id}`,
            }));
    }

    // THREAD page
    let items = [];
    let got = false; // did the site's own API response for this thread page arrive?
    const grab = () => {
        for (const c of caught()) {
            if (c.url.includes(`/thread/${ud.threadId}/page/`)) {
                items = ((c.json.response || {}).item_data || []);
                got = true;
            }
        }
    };
    grab();
    // the response can be slower than the fixed 4 s wait: give it a few more seconds before deciding
    for (let w = 0; !got && w < 8; w++) {
        await page.waitForTimeout(1000);
        grab();
    }
    // A page whose JSON never arrived is not an empty page: the thread's replies were not seen at all
    // (Cloudflare block, API error, removed thread). Fail so Apify retries and records the failure.
    // (A captured response with zero in-window replies is a normal end and is handled below.)
    if (!got) {
        throw new Error(`lihkg thread ${ud.threadId} p${ud.pageNo}: no thread-page JSON captured after 12 s `
            + `(blocked, API error or removed thread)`);
    }
    // a continuing chain (depth>0) was only requested because the newer page was fully inside the window,
    // so an empty page of an older number means the response was truncated or broken
    if (items.length === 0 && ud.depth > 0) {
        throw new Error(`lihkg thread ${ud.threadId} p${ud.pageNo}: page returned no replies although the `
            + `newer page was still inside the window (blocked or truncated)`);
    }
    const out = items
        .filter((r) => Number(r.reply_time) >= minEpoch)
        .map((r) => ({
            source: 'lihkg', kind: 'reply', post_id: `r${r.post_id}`, thread_id: ud.threadId,
            title: ud.title, text: String(r.msg || '').replace(/<br\s*\/?>/gi, ' ').replace(/<[^>]+>/g, ' '),
            ts: Number(r.reply_time), likes: r.like_count, dislikes: r.dislike_count, replies: null,
            author_id: r.user ? String(r.user.user_id) : null,
            author: r.user_nickname || null,
            url: `https://lihkg.com/thread/${ud.threadId}/page/${ud.pageNo}`,
        }));
    const earliest = items.length ? Math.min(...items.map((r) => Number(r.reply_time))) : 0;
    if (ud.pageNo > 1 && earliest >= minEpoch && ud.depth + 1 < ud.maxPagesPerThread) {
        const p = ud.pageNo - 1;
        await context.enqueueRequest({
            url: `https://lihkg.com/thread/${ud.threadId}/page/${p}`,
            userData: { ...ud, pageNo: p, depth: ud.depth + 1 },
        });
    }
    log.info(`lihkg thread ${ud.threadId} p${ud.pageNo}: ${out.length} replies in window`);
    return out;
}
