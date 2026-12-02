// Page function for apify/cheerio-scraper.
// Blind (teamblind.com/kr) company boards, where authors are verified employees of the company
// they work for. LIST pages enqueue each post and the next list page; POST pages are read from
// their schema.org DiscussionForumPosting data (headline, text, datePublished, likes, comments,
// and the author's employer, which marks insider posts).
async function pageFunction(context) {
    const { $, request, log } = context;
    const ud = request.userData;
    const base = 'https://www.teamblind.com';

    if (ud.label === 'LIST') {
        const links = new Set();
        $('a[href^="/kr/post/"]').each((i, a) => links.add($(a).attr('href').split('?')[0]));
        const pending = [];
        for (const href of links) {
            pending.push(context.enqueueRequest({
                url: base + encodeURI(decodeURI(href)),
                userData: { ...ud, label: 'POST' },
            }));
        }
        await Promise.all(pending);
        const page = ud.page || 1;
        if (links.size && page < ud.maxPages) {
            await context.enqueueRequest({
                url: `${base}/kr/company/${encodeURIComponent(ud.company)}/posts?page=${page + 1}`,
                userData: { ...ud, label: 'LIST', page: page + 1 },
            });
        }
        log.info(`blind ${ud.symbol} list p=${page}: ${links.size} posts`);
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
    if (!post) return null;
    const stat = post.interactionStatistic || {};
    const affiliation = post.author && post.author.affiliation ? post.author.affiliation.name : null;
    const slug = decodeURI(request.url).split('/kr/post/')[1] || request.url;
    return {
        source: 'blind',
        symbol: ud.symbol,
        company: ud.company,
        post_id: slug,
        title: post.headline || '',
        text: post.text || '',
        ts: post.datePublished,
        likes: stat.userInteractionCount || 0,
        comments: post.commentCount || 0,
        affiliation: affiliation,
        url: request.url,
    };
}
