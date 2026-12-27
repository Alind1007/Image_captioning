// Mathphrase handles the expression locally. Only local speech voices are selected.
const samples = ["\\sqrt{x}+y", "\\sqrt{x+y}", "\\frac{a+b}{c}", "x^{2+y}"];
const panel = document.querySelector("[data-equation]");
if (panel) {
  const input = panel.querySelector("input"),
    play = panel.querySelector("[data-play]"),
    phrase = panel.querySelector("output"),
    info = panel.querySelector("[role=status]"),
    math = panel.querySelector("[data-notation]"),
    parts = panel.querySelector("[data-parts]");
  let audio,
    utterance,
    version = 0;
  function stop() {
    version++;
    if (audio) {
      audio.pause();
      audio = null;
    }
    if (utterance) {
      speechSynthesis.cancel();
      utterance = null;
    }
    play.textContent = "▶  Listen";
    info.textContent = "";
  }
  function render() {
    stop();
    math.replaceChildren();
    parts.replaceChildren();
    play.disabled = true;
    phrase.textContent = "";
    const source = input.value.trim();
    if (!source) {
      info.textContent = "Enter a short equation or choose an example.";
      return;
    }
    try {
      const { tree } = Mathphrase.score(source);
      const formatted = new DOMParser().parseFromString(
        Mathphrase.toMathml(source),
        "application/xml",
      );
      // Copy only presentation MathML elements and literal text from the parser.
      function safe(el) {
        if (el.nodeType === 3) return document.createTextNode(el.data);
        if (!/^m[a-z]+$/.test(el.localName)) throw Error();
        const node = document.createElementNS(
          "http://www.w3.org/1998/Math/MathML",
          el.localName,
        );
        node.append(...Array.from(el.childNodes, safe));
        return node;
      }
      math.append(safe(formatted.documentElement));
      phrase.textContent = Mathphrase.speak(source, { style: "structured" });
      const names = {
        root: "root",
        seq: "sequence",
        frac: "fraction",
        sup: "power",
        sub: "subscript",
      };
      let count = 0;
      function branch(n, depth) {
        if (++count > 32 || depth > 5) return;
        const li = document.createElement("li");
        const s = document.createElement("span");
        s.textContent = n.value || names[n.kind] || n.kind;
        li.append(s);
        if (n.kids.length && depth < 5 && count < 32) {
          const list = document.createElement("ul");
          for (const kid of n.kids) {
            const next = branch(kid, depth + 1);
            if (next) list.append(next);
          }
          li.append(list);
        }
        return li;
      }
      parts.append(branch(tree, 0));
      if (count > 32) info.textContent = "Showing the first 32 parts.";
      play.disabled = false;
      panel.dispatchEvent(new CustomEvent("parsed", { detail: tree }));
    } catch {
      info.textContent =
        "I can’t read that expression. Check the braces or try an example.";
    }
  }
  play.onclick = () => {
    if (audio || utterance) {
      stop();
      return;
    }
    const ticket = ++version;
    const end = () => {
      if (ticket === version) stop();
    };
    const fail = () => {
      if (ticket !== version) return;
      stop();
      info.textContent =
        "No local voice available. Choose a sample to hear its recording.";
    };
    const record = () => {
      if (ticket !== version) return;
      const index = samples.indexOf(input.value.trim());
      if (index < 0) {
        fail();
        return;
      }
      utterance = null;
      audio = new Audio(new URL("./" + index + ".mp3", import.meta.url));
      audio.onended = end;
      audio.play().catch(fail);
    };
    play.textContent = "■  Stop";
    const voice = window.speechSynthesis
      ?.getVoices()
      .find((v) => v.localService && /^en\b/.test(v.lang));
    if (voice) {
      utterance = new SpeechSynthesisUtterance(phrase.textContent);
      utterance.voice = voice;
      utterance.rate = 0.88;
      utterance.onend = end;
      utterance.onerror = record;
      speechSynthesis.speak(utterance);
    } else record();
  };
  window.speechSynthesis?.getVoices();
  panel.querySelectorAll("[data-example]").forEach(
    (b, i) =>
      (b.onclick = () => {
        input.value = samples[i];
        render();
      }),
  );
  input.oninput = render;
  input.onkeydown = (e) => {
    if (e.key === "Enter" && !play.disabled) play.click();
  };
  addEventListener("pagehide", stop);
  render();
}
