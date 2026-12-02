// Page function for apify/cheerio-scraper.
// Walks a public Telegram channel's web preview (t.me/s/<channel>) backwards in time,
// one page of ~20 messages per request, until it passes userData.minTs.
async function pageFunction(context) {
    const { $, request, log } = context;
    const ud = request.userData;

    const parseCount = (txt) => {
        if (!txt) return null;
        const s = txt.trim().replace(/,/g, '');
        const m = s.match(/^([\d.]+)\s*([KMB]?)$/i);
        if (!m) return null;
        const mult = { '': 1, K: 1e3, M: 1e6, B: 1e9 }[m[2].toUpperCase()];
        return Math.round(parseFloat(m[1]) * mult);
    };

    let subscribers = null;
    $('.tgme_channel_info_counter').each((i, el) => {
        if ($(el).find('.counter_type').text().trim().startsWith('subscriber')) {
            subscribers = parseCount($(el).find('.counter_value').text());
        }
    });

    const items = [];
    let minId = null;
    let oldest = null;
    $('.tgme_widget_message').each((i, el) => {
        const m = $(el);
        const dataPost = m.attr('data-post') || '';
        const id = parseInt(dataPost.split('/')[1], 10);
        const ts = m.find('.tgme_widget_message_date time').attr('datetime');
        if (!id || !ts) return;
        let reactions = 0;
        m.find('.tgme_reaction').each((j, r) => {
            const n = parseCount($(r).text().replace(/[^\d.KMB]/gi, ''));
            if (n) reactions += n;
        });
        items.push({
            source: 'telegram',
            channel: ud.channel,
            exchange: ud.exchange || 'HK',
            post_id: dataPost,
            ts: ts,
            text: $('<div>' + (m.find('.tgme_widget_message_text').first().html() || '').replace(/<br\s*\/?>/gi, '\n') + '</div>').text(),
            views: parseCount(m.find('.tgme_widget_message_views').first().text()),
            reactions: reactions,
            forwarded_from: m.find('.tgme_widget_message_forwarded_from_name').text().trim() || null,
            subscribers: subscribers,
            url: `https://t.me/${dataPost}`,
        });
        if (minId === null || id < minId) minId = id;
        if (oldest === null || ts < oldest) oldest = ts;
    });

    const depth = ud.depth || 0;
    // A page in the middle of a chain was only requested because the previous page was still inside
    // the window, so it must hold messages. An empty one means a block / rate limit / broken page,
    // not the end of the history: fail the request so Apify retries it and records the failure.
    // (?before=1 or lower is the genuine start of the channel.)
    if (depth > 0 && items.length === 0) {
        const before = parseInt((request.url.match(/[?&]before=(\d+)/) || [])[1], 10);
        if (!(before <= 1)) {
            throw new Error(`telegram ${ud.channel}: depth=${depth} page ?before=${before} returned no messages `
                + `although the previous page was still inside the window (blocked, rate limited or truncated)`);
        }
    }
    // optional id boundary so several chains can cover disjoint id ranges in parallel
    const aboveStop = !ud.stopBeforeId || minId > ud.stopBeforeId;
    if (minId && oldest && new Date(oldest) >= new Date(ud.minTs) && depth < ud.maxPages && aboveStop) {
        await context.enqueueRequest({
            url: `https://t.me/s/${ud.channel}?before=${minId}`,
            userData: { ...ud, depth: depth + 1 },
        });
    }
    if (depth >= ud.maxPages && oldest && new Date(oldest) >= new Date(ud.minTs)) {
        log.warning(`${ud.channel}: page cap reached before the window start (oldest=${oldest})`);
    }
    log.info(`${ud.channel} depth=${depth} items=${items.length} oldest=${oldest}`);
    return items;
}
