// Page function for apify/cheerio-scraper.
// Daum Finance stock board (board2.finance.daum.net). LIST pages enqueue READ pages for
// posts inside the window (the list only shows a date for older posts, the read page has
// the exact minute and the body) and the next LIST page while still inside the window.
async function pageFunction(context) {
    const { $, request, log } = context;
    const ud = request.userData;
    const base = 'https://board2.finance.daum.net/gaia/do/stock/';

    if (ud.label === 'LIST') {
        let oldestDate = null;
        let inWindow = 0;
        let rows = 0;
        const pending = [];
        $('a[id^="gLsbj_"]').each((i, a) => {
            rows += 1;
            const row = $(a).closest('tr');
            const dt = row.find('td.datetime').text().trim();
            // "HH:MM" means today (KST); otherwise "YY.MM.DD"
            const date = /^\d{2}:\d{2}$/.test(dt) ? ud.todayKst : '20' + dt.replace(/\./g, '-');
            if (oldestDate === null || date < oldestDate) oldestDate = date;
            if (date >= ud.minDate) {
                inWindow += 1;
                const id = $(a).attr('id').replace('gLsbj_', '');
                pending.push(context.enqueueRequest({
                    url: `${base}read?bbsId=stock&articleId=${id}&objCate2=2-${ud.symbol}`,
                    userData: { ...ud, label: 'READ', articleId: id },
                }));
            }
        });
        await Promise.all(pending);
        const page = ud.page || 1;
        // Page N>1 was only requested because page N-1 was still inside the window, so an empty list
        // means a block / broken page, not the end of the board: fail the request so Apify retries it
        // and records the failure instead of silently truncating the chain.
        if (page > 1 && rows === 0) {
            throw new Error(`daum ${ud.symbol}: list page ${page} has no posts although page ${page - 1} `
                + `was still inside the window (blocked or truncated)`);
        }
        if (oldestDate && oldestDate >= ud.minDate && page < ud.maxPages) {
            await context.enqueueRequest({
                url: `${base}list?bbsId=stock&objCate2=2-${ud.symbol}&pageIndex=${page + 1}`,
                userData: { ...ud, label: 'LIST', page: page + 1 },
            });
        }
        log.info(`daum ${ud.symbol} list p=${page} inWindow=${inWindow} oldest=${oldestDate}`);
        return null;
    }

    // READ page
    const info = $('#bbsInfo');
    const num = (s) => {
        const n = parseInt((s || '').replace(/[^\d]/g, ''), 10);
        return Number.isNaN(n) ? null : n;
    };
    let views = null;
    info.find('span').each((i, el) => {
        const prev = el.previousSibling;
        if (prev && prev.type === 'text' && prev.data.includes('조회')) views = num($(el).text());
    });
    return {
        source: 'daum',
        symbol: ud.symbol,
        post_id: ud.articleId,
        written_at_kst: info.find('span.datetime').text().trim(),
        title: $('#bbsTitle').text().trim(),
        body: $('#bbsContent').text().replace(/\s+/g, ' ').trim(),
        likes: num(info.find('.cGd').first().text()),
        views: views,
        author: $('#bbsInfo a.nick').text().trim() || null,
        url: request.url,
    };
}
