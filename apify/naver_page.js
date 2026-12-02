// Page function for apify/cheerio-scraper (JSON responses enabled via additionalMimeTypes).
// Naver Finance 종목토론실 list API, paginated with the returned lastOffset until
// posts are older than userData.minLocal (KST, "YYYY-MM-DDTHH:MM:SS").
async function pageFunction(context) {
    const { request, log } = context;
    const ud = request.userData;
    let data = context.json;
    if (!data && context.body) data = JSON.parse(context.body.toString());
    const res = (data && data.result) || {};
    const posts = res.posts || [];

    const items = posts.map((p) => ({
        source: 'naver',
        symbol: ud.symbol,
        post_id: String(p.id),
        written_at_kst: p.writtenAt,
        title: p.title || '',
        body: (p.contentSwReplaced || '').replace(/<br\s*\/?>/gi, ' ').replace(/<[^>]+>/g, ' '),
        views: p.viewCount,
        likes: p.recommendCount,
        dislikes: p.notRecommendCount,
        reply_depth: p.replyDepth,
        author_id: p.writer ? p.writer.profileId : null,
        author: p.writer ? p.writer.nickname : null,
        holder_verified: !!p.isHolderVerified,
        url: `https://stock.naver.com/domestic/stock/${ud.symbol}/discussion/${p.id}`,
    }));

    const oldest = posts.length ? posts[posts.length - 1].writtenAt : null;
    const depth = ud.depth || 0;
    if (res.lastOffset && oldest && oldest >= ud.minLocal && depth < ud.maxPages) {
        const base = request.url.split('&offset=')[0];
        await context.enqueueRequest({
            url: `${base}&offset=${res.lastOffset}`,
            userData: { ...ud, depth: depth + 1 },
        });
    }
    log.info(`naver ${ud.symbol} depth=${depth} n=${items.length} oldest=${oldest}`);
    return items;
}
