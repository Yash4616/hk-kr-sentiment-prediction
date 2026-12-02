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
    for (const c of caught()) {
        if (c.url.includes(`/thread/${ud.threadId}/page/`)) {
            items = ((c.json.response || {}).item_data || []);
        }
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
