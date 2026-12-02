// Page function for apify/cheerio-scraper (JSON responses enabled via additionalMimeTypes).
// Moomoo per-stock community feed (public, no login): 20 posts per page, newest first, each
// with its preview comments. Pages are chained with the returned more_mark / sequence cursor
// until the oldest post is older than userData.minEpoch (UTC seconds).
async function pageFunction(context) {
    const { request, log } = context;
    const ud = request.userData;
    let data = context.json;
    if (!data && context.body) data = JSON.parse(context.body.toString());
    data = (data && data.data) || data || {};
    const feeds = data.feed || [];

    const text = (parts) => (parts || []).map((x) => x.text
        || (((x.stock || {}).extend_info || {}).full_name) || '').join('').trim();

    const items = [];
    let oldest = null;
    for (const f of feeds) {
        const c = f.feed_comm || f.common || {};
        const ts = parseInt(c.timestamp, 10);
        if (!c.feed_id || !ts) continue;
        if (oldest === null || ts < oldest) oldest = ts;
        if (ts < ud.minEpoch) continue;
        const author = f.author_info || {};
        items.push({
            source: 'moomoo', kind: 'post', symbol: ud.symbol, post_id: String(c.feed_id), ts: ts,
            text: text((f.summary || {}).rich_text),
            likes: (f.like || {}).liked_num || 0, comments: f.comments_total_count || 0,
            views: f.browse_count, shares: f.share_count, author_id: author.user_id || null,
            url: `https://www.moomoo.com/community/feed/${c.feed_id}`,
        });
        for (const ci of (f.comment_items || [])) {
            const cts = parseInt(ci.timestamp, 10);
            if (!ci.comment_id || !cts || cts < ud.minEpoch) continue;
            items.push({
                source: 'moomoo', kind: 'reply', symbol: ud.symbol, post_id: `${c.feed_id}/${ci.comment_id}`,
                parent_id: String(c.feed_id), ts: cts, text: text(ci.rich_text_items),
                likes: (ci.like || {}).liked_num || 0, author_id: (ci.author || {}).user_id || null,
                url: `https://www.moomoo.com/community/feed/${c.feed_id}`,
            });
        }
    }

    const depth = ud.depth || 0;
    // A chained page is only requested when the previous page said has_more and was still inside the
    // window, so zero parseable feeds here means a block / API hiccup, not the end of the feed: fail
    // the request so Apify retries it and records the failure instead of silently truncating.
    // (has_more false never enqueues a next page, so a genuine end does not reach this point.)
    if (depth > 0 && oldest === null) {
        throw new Error(`moomoo ${ud.symbol}: depth=${depth} page returned no parseable feeds although the `
            + `previous page had has_more and was still inside the window (blocked or truncated)`);
    }
    if (data.has_more && data.more_mark && oldest !== null && oldest >= ud.minEpoch && depth < ud.maxPages) {
        const base = request.url.split('&more_mark=')[0];
        await context.enqueueRequest({
            url: `${base}&more_mark=${encodeURIComponent(data.more_mark)}&sequence=${encodeURIComponent(data.sequence || '')}`,
            userData: { ...ud, depth: depth + 1 },
        });
    }
    if (depth >= ud.maxPages && oldest !== null && oldest >= ud.minEpoch) {
        log.warning(`moomoo ${ud.symbol}: page cap reached before the window start`);
    }
    log.info(`moomoo ${ud.symbol} depth=${depth} feeds=${feeds.length} kept=${items.length} oldest=${oldest}`);
    return items;
}
