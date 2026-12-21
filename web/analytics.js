(function () {
  const measurementId = "G-P0QMF67972";
  const existingTag = document.querySelector(`script[src*="googletagmanager.com/gtag/js?id=${measurementId}"]`);

  window.dataLayer = window.dataLayer || [];
  window.gtag = window.gtag || function () {
    window.dataLayer.push(arguments);
  };

  if (!existingTag) {
    const script = document.createElement("script");
    script.async = true;
    script.src = `https://www.googletagmanager.com/gtag/js?id=${measurementId}`;
    document.head.appendChild(script);
    window.gtag("js", new Date());
    window.gtag("config", measurementId);
  }

  document.addEventListener("click", function (event) {
    const link = event.target.closest("[data-track]");
    if (!link || typeof window.gtag !== "function") return;

    window.gtag("event", link.dataset.track, {
      event_category: "outbound_cta",
      link_url: link.href,
      page_location: window.location.href
    });
  });

  // Microsoft Clarity (standard production loading)
  const host = location.hostname.toLowerCase();
  if ((host === "nano-banana.live" || host === "www.nano-banana.live") && window.self === window.top && !window.clarity) {
    (function (c, l, a, r, i, t, y) {
      c[a] = c[a] || function () { (c[a].q = c[a].q || []).push(arguments); };
      t = l.createElement(r);
      t.async = 1;
      t.src = "https://www.clarity.ms/tag/" + i;
      y = l.getElementsByTagName(r)[0];
      y.parentNode.insertBefore(t, y);
    })(window, document, "clarity", "script", "zuee6m1a33");
  }
})();
