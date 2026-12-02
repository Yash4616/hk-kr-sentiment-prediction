// Page function for apify/cheerio-scraper.
// Blind (teamblind.com/kr) company boards, where authors are verified employees of the company
// they work for. LIST pages enqueue each post and the next list page; POST pages are read from
// their schema.org DiscussionForumPosting data (headline, text, datePublished, likes, comments,
// and the author's employer, which marks insider posts).
async function pageFunction(context) {
    const { $, request, log } = context;
    const ud = request.userData;
    const base = 'https://www.teamblind.com';

    // decodeURI throws URIError on malformed escapes (e.g. a stray "%"): fall back to the raw value
    const safeDecode = (s) => {
        try { return decodeURI(s); } catch (e) { return s; }
    };
    const normalizeHref = (href) => {
        try { return encodeURI(decodeURI(href)); } catch (e) { return href; }
    };
    // schema.org interactionStatistic is one InteractionCounter or an array of them (one per
    // interactionType). Likes = sum of the LikeAction counters; counters without a type: the first.
    const likeCount = (stat) => {
        const list = (Array.isArray(stat) ? stat : [stat]).filter((s) => s && typeof s === 'object');
        const n = (s) => Number(s.userInteractionCount) || 0;
        const typeOf = (s) => {
            const t = s.interactionType;
            return typeof t === 'string' ? t : ((t && (t['@type'] || t['@id'])) || '');
        };
        const liked = list.filter((s) => /like/i.test(typeOf(s)));
        if (liked.length) return liked.reduce((sum, s) => sum + n(s), 0);
        const untyped = list.find((s) => !typeOf(s));
        if (untyped) return n(untyped);
        // a single typed object that is not obviously a like counter: keep the previous behaviour
        return !Array.isArray(stat) && list.length === 1 ? n(list[0]) : 0;
    };

    if (ud.label === 'LIST') {
        const links = new Set();
        $('a[href^="/kr/post/"]').each((i, a) => links.add($(a).attr('href').split('?')[0]));
        const page = ud.page || 1;
        // Page N>1 was only requested because page N-1 still had posts (and, when dates are exposed,
        // was still inside the window), so an empty list means a block / broken page, not the end
        // of the board: fail the request so Apify retries it and records the failure.
        if (page > 1 && links.size === 0) {
            throw new Error(`blind ${ud.symbol}: list page ${page} has no posts although page ${page - 1} `
                + `had some (blocked or truncated)`);
        }

        // Optional early stop: only possible when the list exposes a machine-readable date for every
        // post (<time datetime=...> in the post's own row) and userData.minTs is set. Without both,
        // dates are only known on POST pages and paging simply runs to maxPages.
        const minMs = ud.minTs ? Date.parse(ud.minTs) : NaN;
        const dates = new Map();
        if (!Number.isNaN(minMs)) {
            $('a[href^="/kr/post/"]').each((i, a) => {
                const box = $(a).closest('article, li, tr');
                if (!box.length) return;
                const hrefs = new Set();
                box.find('a[href^="/kr/post/"]').each((j, b) => hrefs.add($(b).attr('href').split('?')[0]));
                if (hrefs.size !== 1) return; // row holds several posts: its date is ambiguous
                const t = Date.parse(box.find('time[datetime]').first().attr('datetime') || '');
                if (!Number.isNaN(t)) dates.set([...hrefs][0], t);
            });
        }
        const allOlder = !Number.isNaN(minMs) && links.size > 0 && dates.size === links.size
            && [...dates.values()].every((t) => t < minMs);

        const pending = [];
        for (const href of links) {
            pending.push(context.enqueueRequest({
                url: base + normalizeHref(href),
                userData: { ...ud, label: 'POST' },
            }));
        }
        await Promise.all(pending);
        if (allOlder) {
            log.info(`blind ${ud.symbol} list p=${page}: every post is older than ${ud.minTs}, stop paging`);
        } else if (links.size && page < ud.maxPages) {
            await context.enqueueRequest({
                url: `${base}/kr/company/${encodeURIComponent(ud.company)}/posts?page=${page + 1}`,
                userData: { ...ud, label: 'LIST', page: page + 1 },
            });
        }
        log.info(`blind ${ud.symbol} list p=${page}: ${links.size} posts (dated: ${dates.size})`);
        return null;
    }

    // POST page
    let post = null;
    $('script[type="application/ld+json"]').each((i, el) => {
        try {
            const data = JSON.parse($(el).html());
            for (const d of (Array.isArray(data) ? data : [data])) {
                if (d['@type'] === 'DiscussionForumPosting') post = d;
            }
        } catch (e) { /* not JSON */ }
    });
    if (!post) {
        log.warning(`blind ${ud.symbol}: no DiscussionForumPosting data on ${request.url}`);
        return null;
    }
    const affiliation = post.author && post.author.affiliation ? post.author.affiliation.name : null;
    const slug = safeDecode(request.url).split('/kr/post/')[1] || request.url;
    return {
        source: 'blind',
        symbol: ud.symbol,
        company: ud.company,
        post_id: slug,
        title: post.headline || '',
        text: post.text || '',
        ts: post.datePublished,
        likes: likeCount(post.interactionStatistic),
        comments: post.commentCount || 0,
        affiliation: affiliation,
        url: request.url,
    };
}
