"""
Prompt Generator for Web Page Generation Dataset.
Combines parameters to create thousands of unique and varied prompts.
"""

import random
import json
from typing import List, Dict
from pathlib import Path


# === WEB PAGE CATEGORIES ===
CATEGORIES = [
    # Business
    {"name": "landing page", "context": "SaaS product"},
    {"name": "corporate website", "context": "B2B company"},
    {"name": "mobile app landing page", "context": "iOS/Android application"},
    {"name": "digital agency website", "context": "creative services"},
    {"name": "online course landing page", "context": "digital education"},
    {"name": "consulting firm website", "context": "professional services"},
    {"name": "webinar landing page", "context": "online event"},
    {"name": "tech startup website", "context": "emerging company"},
    {"name": "saaS dashboard landing", "context": "software platform"},
    {"name": "solutions page", "context": "enterprise software"},
    # E-commerce
    {"name": "online clothing store", "context": "fashion e-commerce"},
    {"name": "product marketplace", "context": "multi-vendor platform"},
    {"name": "accessories shop", "context": "small products"},
    {"name": "subscription box site", "context": "monthly subscription"},
    {"name": "digital products store", "context": "instant downloads"},
    {"name": "luxury boutique", "context": "premium shopping"},
    {"name": "electronics store", "context": "tech products"},
    {"name": "home decor shop", "context": "furniture and decor"},
    # Personal
    {"name": "designer portfolio", "context": "creative professional"},
    {"name": "freelancer website", "context": "independent contractor"},
    {"name": "personal blog", "context": "personal content"},
    {"name": "photographer portfolio", "context": "visual portfolio"},
    {"name": "author website", "context": "published writer"},
    {"name": "developer portfolio", "context": "tech portfolio"},
    {"name": "artist portfolio", "context": "visual artist"},
    {"name": "personal resume site", "context": "job seeking"},
    # Niche specific
    {"name": "restaurant website", "context": "food and dining"},
    {"name": "hotel booking site", "context": "hospitality"},
    {"name": "gym fitness website", "context": "fitness center"},
    {"name": "medical clinic site", "context": "healthcare"},
    {"name": "real estate agency", "context": "property listings"},
    {"name": "online learning platform", "context": "education"},
    {"name": "conference event site", "context": "event management"},
    {"name": "productivity app site", "context": "productivity tool"},
    {"name": "personal finance app", "context": "fintech"},
    {"name": "dating platform", "context": "dating service"},
    {"name": "travel blog", "context": "travel and tourism"},
    {"name": "pet products store", "context": "pet industry"},
    {"name": "music artist website", "context": "music industry"},
    {"name": "gaming platform", "context": "gaming community"},
    {"name": "news portal", "context": "news and media"},
    {"name": "sports team website", "context": "sports organization"},
    {"name": "nonprofit organization", "context": "charity and causes"},
    {"name": "religious organization", "context": "faith community"},
]

# === DESIGN STYLES ===
STYLES = [
    {
        "name": "minimalist and clean",
        "colors": "white, black, gray",
        "trait": "ample white space",
    },
    {
        "name": "modern and vibrant",
        "colors": "bright gradients",
        "trait": "saturated colors",
    },
    {
        "name": "corporate professional",
        "colors": "blue, gray, white",
        "trait": "serious and trustworthy",
    },
    {
        "name": "elegant dark mode",
        "colors": "black, gold, dark gray",
        "trait": "premium dark aesthetic",
    },
    {
        "name": "playful and colorful",
        "colors": "pastel multicolor",
        "trait": "fun and approachable",
    },
    {
        "name": "brutalist",
        "colors": "high contrast",
        "trait": "large typography, raw design",
    },
    {
        "name": "glassmorphism",
        "colors": "transparencies, blur effects",
        "trait": "glass-like elements",
    },
    {"name": "neumorphism", "colors": "soft tones", "trait": "soft 3D extrusions"},
    {
        "name": "retro vintage",
        "colors": "sepia, desaturated",
        "trait": "nostalgic aesthetic",
    },
    {
        "name": "futuristic tech",
        "colors": "neon, cyberpunk",
        "trait": "high-tech appearance",
    },
    {
        "name": "eco-friendly",
        "colors": "greens, earth tones",
        "trait": "natural and sustainable",
    },
    {
        "name": "luxury premium",
        "colors": "black, gold, white",
        "trait": "sophisticated elegance",
    },
    {
        "name": "medical clean",
        "colors": "light blue, white",
        "trait": "hygienic and trustworthy",
    },
    {"name": "food appetizing", "colors": "warm tones", "trait": "stimulates appetite"},
    {
        "name": "industrial",
        "colors": "concrete, metal, dark",
        "trait": "raw industrial feel",
    },
    {
        "name": "scandinavian",
        "colors": "light wood, white, soft",
        "trait": "simple and functional",
    },
]

# === FRAMEWORKS AND TECHNOLOGIES ===
FRAMEWORKS = [
    "HTML5 + CSS3 pure (no frameworks)",
]

# === POSSIBLE COMPONENTS ===
COMPONENTS = [
    # Navigation
    {
        "name": "responsive navbar",
        "variations": ["sticky", "transparent", "sidebar", "mega menu"],
    },
    {
        "name": "hero section",
        "variations": [
            "with video background",
            "with slider",
            "with animation",
            "split screen",
        ],
    },
    {
        "name": "comprehensive footer",
        "variations": ["multi-column", "minimal", "with newsletter signup"],
    },
    # Content
    {
        "name": "features grid",
        "variations": ["3 columns", "4 columns", "alternating layout"],
    },
    {
        "name": "testimonials section",
        "variations": ["carousel", "grid layout", "single featured"],
    },
    {
        "name": "pricing tables",
        "variations": ["3 tiers", "comparison view", "monthly/yearly toggle"],
    },
    {
        "name": "image gallery",
        "variations": ["masonry", "grid", "lightbox", "carousel"],
    },
    {
        "name": "team section",
        "variations": ["cards", "circular photos", "hover effects"],
    },
    {"name": "FAQ accordion", "variations": ["simple", "with search", "categorized"]},
    {"name": "stats section", "variations": ["counters", "charts", "progress bars"]},
    {"name": "clients logos", "variations": ["carousel", "grid", "infinite marquee"]},
    # Forms
    {
        "name": "contact form",
        "variations": ["simple", "multi-step", "with map integration"],
    },
    {
        "name": "newsletter signup",
        "variations": ["inline", "modal popup", "footer embedded"],
    },
    {
        "name": "login registration",
        "variations": ["simple form", "social login", "multi-step"],
    },
    {
        "name": "search bar",
        "variations": ["simple", "advanced filters", "with autocomplete"],
    },
    {
        "name": "booking form",
        "variations": ["date picker", "multi-step", "with availability"],
    },
    # E-commerce
    {
        "name": "product cards",
        "variations": ["grid layout", "list view", "quick view modal"],
    },
    {
        "name": "shopping cart",
        "variations": ["sidebar drawer", "dedicated page", "mini cart"],
    },
    {
        "name": "product gallery",
        "variations": ["thumbnails", "zoom on hover", "360 view"],
    },
    {
        "name": "filters and sorting",
        "variations": ["sidebar filters", "top bar", "dropdown menus"],
    },
    {
        "name": "product reviews",
        "variations": ["star ratings", "detailed reviews", "with photos"],
    },
    # Blog/Content
    {"name": "blog post grid", "variations": ["card layout", "list view", "masonry"]},
    {
        "name": "single post layout",
        "variations": ["classic", "magazine style", "minimal"],
    },
    {
        "name": "content sidebar",
        "variations": ["right sidebar", "left sidebar", "floating"],
    },
    {"name": "related posts", "variations": ["carousel", "grid", "horizontal list"]},
    {
        "name": "author bio section",
        "variations": ["compact", "detailed", "with social links"],
    },
    # UI Elements
    {
        "name": "call-to-action section",
        "variations": ["hero CTA", "inline CTA", "sticky bar"],
    },
    {
        "name": "video section",
        "variations": ["background video", "modal popup", "embedded player"],
    },
    {
        "name": "animated buttons",
        "variations": ["primary/secondary", "with hover effects", "with icons"],
    },
    {
        "name": "social media links",
        "variations": ["icons only", "with labels", "animated"],
    },
    {"name": "cookie consent banner", "variations": ["bottom bar", "popup", "minimal"]},
    {"name": "language selector", "variations": ["dropdown", "flags", "text only"]},
]

# === TARGET AUDIENCES ===
AUDIENCES = [
    {"name": "tech startups", "tone": "innovative, dynamic"},
    {"name": "small and medium businesses", "tone": "accessible, reliable"},
    {"name": "international corporations", "tone": "professional, serious"},
    {"name": "creative freelancers", "tone": "personal, unique"},
    {"name": "marketing agencies", "tone": "creative, impactful"},
    {"name": "B2B companies", "tone": "professional, results-driven"},
    {"name": "B2C companies", "tone": "friendly, persuasive"},
    {"name": "nonprofits", "tone": "inspiring, transparent"},
    {"name": "educational institutions", "tone": "informative, accessible"},
    {"name": "healthcare providers", "tone": "trustworthy, empathetic"},
    {"name": "financial services", "tone": "secure, professional"},
    {"name": "millennials and Gen Z", "tone": "modern, authentic"},
    {"name": "luxury consumers", "tone": "exclusive, sophisticated"},
    {"name": "budget-conscious users", "tone": "value-focused, friendly"},
]

# === SPECIFIC REQUIREMENTS ===
REQUIREMENTS = [
    "Must be fully responsive (mobile-first approach)",
    "SEO optimized with proper meta tags",
    "Accessible (WCAG 2.1 AA compliant)",
    "Performance optimized (lazy loading, image optimization)",
    "Smooth CSS transitions and animations",
    "Cross-browser compatible (Chrome, Firefox, Safari, Edge)",
    "Scroll-triggered animations",
    "Micro-interactions on hover and click",
    "Conversion optimized (strategic CTAs)",
    "Dark mode toggle functionality",
    "Fade-in and slide-in entrance animations",
    "Parallax scrolling effects",
    "Intersection Observer for scroll effects",
    "Optimized for Core Web Vitals",
]


class PromptGenerator:
    """Generates varied prompts for web model training."""

    def __init__(self, seed: int = 42):
        random.seed(seed)
        self.generated_prompts = set()

    def generate_single_prompt(self) -> Dict:
        """Generates a single prompt by combining random parameters."""

        # Select categories
        category = random.choice(CATEGORIES)
        style = random.choice(STYLES)
        framework = random.choice(FRAMEWORKS)
        audience = random.choice(AUDIENCES)
        requirement = random.choice(REQUIREMENTS)

        # Select 3-6 components
        num_components = random.randint(3, 6)
        selected_components = random.sample(COMPONENTS, num_components)

        # Add variations to components
        components_with_variations = []
        for comp in selected_components:
            if random.random() > 0.3:  # 70% chance to specify variation
                variation = random.choice(comp["variations"])
                components_with_variations.append(f"{comp['name']} ({variation})")
            else:
                components_with_variations.append(comp["name"])

        # Build the prompt
        prompt_text = f"""Create a {category['name']} for {category['context']}.

**Design Style:** {style['name']}
- Color palette: {style['colors']}
- Key characteristic: {style['trait']}

**Framework to use:** {framework}

**Target audience:** {audience['name']}
- Tone: {audience['tone']}

**Required components:**
{''.join(f'- {c}\n' for c in components_with_variations)}

**Specific requirement:** {requirement}

Provide complete, production-ready code. Include all necessary HTML, CSS, and JavaScript.
The design must be professional and ready for deployment."""

        # Metadata for the dataset
        metadata = {
            "category": category["name"],
            "context": category["context"],
            "style": style["name"],
            "style_colors": style["colors"],
            "style_trait": style["trait"],
            "framework": framework,
            "audience": audience["name"],
            "audience_tone": audience["tone"],
            "components": [c["name"] for c in selected_components],
            "requirement": requirement,
            "difficulty": random.choice(["beginner", "intermediate", "advanced"]),
        }

        return {"prompt": prompt_text, "metadata": metadata}

    def generate_batch(self, count: int) -> List[Dict]:
        """Generates a batch of unique prompts."""
        prompts = []

        while len(prompts) < count:
            prompt_data = self.generate_single_prompt()

            # Avoid duplicates
            prompt_hash = hash(prompt_data["prompt"])
            if prompt_hash not in self.generated_prompts:
                self.generated_prompts.add(prompt_hash)
                prompts.append(prompt_data)

        return prompts

    def save_to_file(self, prompts: List[Dict], output_path: str):
        """Saves prompts to JSON/JSONL file."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if path.suffix == ".jsonl":
            with open(path, "w", encoding="utf-8") as f:
                for p in prompts:
                    f.write(json.dumps(p, ensure_ascii=False) + "\n")
        else:  # .json
            with open(path, "w", encoding="utf-8") as f:
                json.dump(prompts, f, ensure_ascii=False, indent=2)

        print(f"[OK] {len(prompts)} prompts saved to {output_path}")


def main():
    """Generates 20,000 prompts for the web dataset."""

    print("Prompt Generator for Web Dataset")
    print("=" * 50)

    generator = PromptGenerator(seed=42)

    # Generate in batches to avoid memory issues
    batch_size = 5000
    total_prompts = 20000

    all_prompts = []
    for i in range(0, total_prompts, batch_size):
        print(f"\nGenerating batch {i//batch_size + 1}...")
        batch = generator.generate_batch(batch_size)
        all_prompts.extend(batch)

    # Save results
    generator.save_to_file(all_prompts, "data/prompts/web_prompts_20k.jsonl")

    # Also save sample for inspection
    generator.save_to_file(all_prompts[:100], "data/prompts/web_prompts_sample.json")

    print("\n" + "=" * 50)
    print("[OK] Generation complete!")
    print(f"Total prompts: {len(all_prompts)}")
    print(f"Files created:")
    print(f"   - data/prompts/web_prompts_20k.jsonl")
    print(f"   - data/prompts/web_prompts_sample.json")


if __name__ == "__main__":
    main()
