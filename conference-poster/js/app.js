const sections = [
    "introduction",
    "coefficient",
    "workflow",
    "pinn",
    "quality",
    "future",
    "conclusion"
];

async function loadSection(section) {
    try {
        const response = await fetch(`content/${section}.html`);

        if (!response.ok) {
            throw new Error(`Could not load ${section}`);
        }

        const content = await response.text();
        document.getElementById(section).innerHTML = content;

    } catch (error) {
        console.error(error);
        document.getElementById(section).innerHTML =
            `<h2>${section}</h2><p>Content could not be loaded.</p>`;
    }
}

sections.forEach(loadSection);
