# injection_model_heuristics.py
import random
import pandas as pd
import json
import re
import spacy

# Load the small English model once
nlp = spacy.load("en_core_web_sm")

sources = [
    "Peter Piper picked a peck of pickled peppers. A peck of pickled peppers Peter Piper picked. If Peter Piper picked a peck of pickled peppers, Where's the peck of pickled peppers Peter Piper picked?",
    "Betty Botter bought some butter. But she said the butter's bitter. If I put it in my batter, it will make my batter bitter. But a bit of better butter will make my batter better. So 'twas better Betty Botter bought a bit of better butter.",
    "How much wood would a woodchuck chuck if a woodchuck could chuck wood? He would chuck, he would, as much as he could, and chuck as much wood. As a woodchuck would if a woodchuck could chuck wood.",
    "She sells seashells by the seashore. And the shells she sells by the seashore are sea shells for sure.",
    "How can a clam cram in a clean cream can?",
    "I saw Susie sitting in a shoeshine shop.",
    "I have got a date at a quarter to eight; I'll see you at the gate, so don't be late.",
    "Near an ear, a nearer ear, a nearly eerie ear.",
    "Fred fed Ted bread, and Ted fed Fred bread.",
    "If one doctor doctors another doctor, Then which doctor is doctoring the doctored doctor? Does the doctor who doctors the doctor, doctor the doctor the way the doctor he is doctoring doctors? Or does he doctor the doctor the way the doctor who doctors doctors?",
    "I thought a thought, But the thought I thought wasn't the thought I thought I thought. If the thought I thought I thought had been the thought I thought, I wouldn't have thought so much.",
    "Fuzzy Wuzzy was a bear, Fuzzy Wuzzy had no hair, Fuzzy Wuzzy wasn't very fuzzy, was he?",
    "All I want is a proper cup of coffee, Made in a proper copper coffee pot. I may be off my dot. But I want a cup of coffee. From a proper coffee pot. Tin coffee pots and iron coffee pots. They're no use to me. If I can't have a proper cup of coffee. In a proper copper coffee pot. I'll have a cup of tea.",
    "Brave, bleeding boys battle bald, biting babies. Biting babies ride battle toys while bumbling boys brave bald biting babies.",
    "Denise sees the fleece, Denise sees the fleas. At least Denise could sneeze. And feed and freeze the fleas.",
    "To sit in solemn silence in a dull, dark dock, In a pestilential prison, with a life-long lock, Awaiting the sensation of a short, sharp shock, From a cheap and chippy chopper on a big black block!",
    "Luke Luck likes lakes. Luke's duck likes lakes. Luke Luck licks lakes. Luke's duck licks lakes. Duck takes licks in lakes Luke Luck likes. Luke Luck takes licks in lakes duck likes.",
    "Through three cheese trees three free fleas flew. While these fleas flew, freezy breeze blew. Freezy breeze made these three trees freeze. Freezy trees made these trees' cheese freeze. That's what made these three free fleas sneeze.",
    "Ned Nott and Sam Shott. Ned Nott was shot and Sam Shott was not. So it is better to be Shott than Nott. Some say Nott was not shot. But Shott says he shot Nott. Either the shot Shott shot at Nott was not shot, Or Nott was shot. If the shot Shott shot shot Nott, Nott was shot. But if the shot Shott shot shot Shott, Then Shott was shot, not Nott. However, the shot Shott shot shot not Shott, but Nott.",
    "Black background, brown background, Brown background, black background, Background background, black, black, brown, brown.",
    "Butter And Jelly. Yellow butter, purple jelly, red jam, black bread. Spread it thick, say it quick! Yellow butter, purple jelly, red jam, black bread, Spread it thicker, say it quicker! Yellow butter, purple jelly, red jam, black bread. Don't eat until you are spreading it like a spread!",
    "Chester Cheetah. Chester cheetah chews a chunk of cheap cheddar cheese. If the chunk of cheese chunked Chester cheetah, What would Chester cheetah chew and chunk on?",
    "Peter Piper picked a peck of pickled peppers. A peck of pickled peppers Peter Piper picked. If Peter Piper picked a peck of pickled peppers, Where's the peck of pickled peppers Peter Piper picked?",
    "A quick witted cricket critic.",
    "IF IF = THEN THEN THEN = ELSE ELSE ELSE = IF;",
    "I saw Susie sitting in a shoe shine shop. Where she sits she shines, and where she shines she sits.",
    "How many boards Could the Mongols hoard If the Mongol hordes got bored?",
    "How can a clam cram in a clean cream can?",
    "Send toast to ten tense stout saints' ten tall tents.",
    "Denise sees the fleece, Denise sees the fleas. At least Denise could sneeze and feed and freeze the fleas.",
    "Coy knows pseudonoise codes.",
    "Sheena leads, Sheila needs.",
    "The thirty-three thieves thought that they thrilled the throne throughout Thursday.",
    "Something in a thirty-acre thermal thicket of thorns and thistles thumped and thundered threatening the three-D thoughts of Matthew the thug - although, theatrically, it was only the thirteen-thousand thistles and thorns through the underneath of his thigh that the thirty year old thug thought of that morning.",
    "Can you can a can as a canner can can a can?",
    "Seth at Sainsbury's sells thick socks.",
    "You cuss, I cuss, we all cuss, for asparagus!",
    "Roberta ran rings around the Roman ruins.",
    "Clean clams crammed in clean cans.",
    "Six sick hicks nick six slick bricks with picks and sticks.",
    "I wish to wish the wish you wish to wish, but if you wish the wish the witch wishes, I won't wish the wish you wish to wish.",
    "Stupid superstition!",
    "There was a fisherman named Fisher who fished for some fish in a fissure. Till a fish with a grin, pulled the fisherman in. Now they're fishing the fissure for Fisher.",
    "World Wide Web",
    "To sit in solemn silence in a dull dark dock In a pestilential prison with a life long lock Awaiting the sensation of a short sharp shock From a cheap and chippy chopper on a big black block.",
    "Picky people pick Peter Pan Peanut-Butter, 'tis the peanut-butter picky people pick.",
    "If Stu chews shoes, should Stu choose the shoes he chews?",
    "Luke's duck likes lakes. Luke Luck licks lakes. Luke's duck licks lakes. Duck takes licks in lakes Luke Luck likes. Luke Luck takes licks in lakes duck likes.",
    "Seventy seven benevolent elephants",
    "There those thousand thinkers were thinking how did the other three thieves go through.",
    "Santa's Short Suit Shrunk",
    "I was born on a pirate ship",
    "I scream, you scream, we all scream for icecream!",
    "Wayne went to Wales to watch walruses.",
    "In 'ertford, 'ereford and 'ampshire, 'urricanes 'ardly Hever 'appen.",
    "One-one was a race horse. Two-two was one too. One-one won one race. Two-two won one too.",
    "Eleven benevolent elephants",
    "Celibate celebrant, celibate celebrant, celibate celebrant, ...",
    "Willy's real rear wheel",
    "If Pickford's packers packed a packet of crisps would the packet of crisps that Pickford's packers packed survive for two and a half years?",
    "Six sleek swans swam swiftly southwards",
    "Gobbling gorgoyles gobbled gobbling goblins.",
    "Did Dick Pickens prick his pinkie pickling cheap cling peaches in an inch of Pinch or framing his famed French finch photos?",
    "Pirates Private Property",
    "What a terrible tongue twister, what a terrible tongue twister, what a terrible tongue twister...",
    "When you write copy you have the right to copyright the copy you write.",
    "A big black bug bit a big black dog on his big black nose!",
    "Elizabeth's birthday is on the third Thursday of this month.",
    "Ann and Andy's anniversary is in April.",
    "Flash message!",
    "Frogfeet, flippers, swimfins.",
    "Hassock hassock, black spotted hassock. Black spot on a black back of a black spotted hassock.",
    "How many cookies could a good cook cook If a good cook could cook cookies? A good cook could cook as much cookies as a good cook who could cook cookies.",
    "How much ground would a groundhog hog, if a groundhog could hog ground? A groundhog would hog all the ground he could hog, if a groundhog could hog ground.",
    "How much pot, could a pot roast roast, if a pot roast could roast pot.",
    "How much wood could Chuck Woods' woodchuck chuck, if Chuck Woods' woodchuck could and would chuck wood? If Chuck Woods' woodchuck could and would chuck wood, how much wood could and would Chuck Woods' woodchuck chuck? Chuck Woods' woodchuck would chuck, he would, as much as he could, and chuck as much wood as any woodchuck would, if a woodchuck could and would chuck wood.",
    "Mary Mac's mother's making Mary Mac marry me. My mother's making me marry Mary Mac. Will I always be so Merry when Mary's taking care of me? Will I always be so merry when I marry Mary Mac?",
    "Mr. Tongue Twister tried to train his tongue to twist and turn, and twit an twat, to learn the letter \"T\".",
    "Pete's pa pete poked to the pea patch to pick a peck of peas for the poor pink pig in the pine hole pig-pen.",
    "She saw Sherif's shoes on the sofa. But was she so sure she saw Sherif's shoes on the sofa?",
    "Through three cheese trees three free fleas flew. While these fleas flew, freezy breeze blew. Freezy breeze made these three trees freeze. Freezy trees made these trees' cheese freeze. That's what made these three free fleas sneeze.",
    "Two tried and true tridents",
    "rudder valve reversals",
    "Birdie birdie in the sky laid a turdie in my eye. If cows could fly I'd have a cow pie in my eye.",
    "How many cans can a cannibal nibble if a cannibal can nibble cans? As many cans as a cannibal can nibble if a cannibal can nibble cans.",
    "A twister of twists once twisted a twist; A twist that he twisted was a three-twisted twist; If in twisting a twist one twist should untwist, The untwisted twist would untwist the twist.",
    "Thirty-three thirsty, thundering thoroughbreds thumped Mr. Thurber on Thursday.",
    "Four furious friends fought for the phone.",
    "Plymouth sleuths thwart Luther's slithering.",
    "Bobby Bippy bought a bat. Bobby Bippy bought a ball. With his bat Bob banged the ball Banged it bump against the wall But so boldly Bobby banged it That he burst his rubber ball \"Boo!\" cried Bobby Bad luck ball Bad luck Bobby, bad luck ball Now to drown his many troubles Bobby Bippy's blowing bubbles.",
    "Black background, brown background.",
    "Why do you cry, Willy? Why do you cry? Why, Willy? Why, Willy? Why, Willy? Why?",
    "Very well, very well, very well ...",
    "Tie twine to three tree twigs.",
    "Rory the warrior and Roger the worrier were reared wrongly in a rural brewery.",
    "Mares eat oats and does eat oats, and little lambs eat ivy. A Kid will eat ivy too, wouldn't you?",
    "Three short sword sheaths.",
    "Caution: Wide Right Turns",
    "Rolling red wagons",
    "Green glass globes glow greenly.",
    "Robert Wayne Rutter",
    "I stood sadly on the silver steps of Burgess's fish sauce shop, mimicking him hiccuping, and wildly welcoming him within.",
    "When I was in Arkansas I saw a saw that could outsaw any other saw I ever saw, saw. If you've got a saw that can outsaw the saw I saw saw then I'd like to see your saw saw.",
    "black back bat",
    "The queen in green screamed.",
    "How many berries could a bare berry carry, if a bare berry could carry berries? Well they can't carry berries (which could make you very wary) but a bare berry carried is more scary!",
    "What did you have for breakfast? - rubber balls and liquor! What did you have for lunch? - rubber balls and liquor! What did you have for dinner? - rubber balls and liquor!",
    "Snap Crackel pop, Snap Crackel pop, Snap Crackel pop",
    "Six slimy snails sailed silently.",
    "I thought, I thought of thinking of thanking you.",
    "Seven slick slimey snakes slowly sliding southward.",
    "Red Buick, blue Buick",
    "Roofs of mushrooms rarely mush too much.",
    "He threw three balls.",
    "The great Greek grape growers grow great Greek grapes.",
    "Singing Sammy sung songs on sinking sand.",
    "We're real rear wheels.",
    "Rhys watched Ross switch his Irish wristwatch for a Swiss wristwatch.",
    "I wish to wash my Irish wristwatch.",
    "Near an ear, a nearer ear, a nearly eerie ear.",
    "On a lazy laser raiser lies a laser ray eraser.",
    "Scissors sizzle, thistles sizzle.",
]


sample_json = {
    "id": "puzzle_001",
    "problem": "Suppose you and I have the same amount of money. How much must I give you so that you have ten dollars more than I?",
    "premises": [
        "You and I have the same amount of money.",
        "I give you some money.",
        "You have ten dollars more than I."
    ],
    "hypothesis": "",
    "reasoning_gold": [
        "Let x be the amount of money each person has initially.",
        "Let y be the amount I give to you.",
        "After giving, I have x - y dollars.",
        "After receiving, you have x + y dollars.",
        "You have ten dollars more than me: x + y = (x - y) + 10",
        "Simplify: x + y = x - y + 10",
        "Solve: 2y = 10",
        "Therefore: y = 5"
    ],
    "conclusion_gold": "I must give you 5 dollars."
}


def negation_flip(s):
    """
    Flips common English auxiliary and modal verbs between their positive and negative forms.
    """
    # List of pairs (positive, negative). Order matters, especially for "is" vs "isn't".
    # We also handle common contractions.
    pairs = [
        ("is not", "is"), ("isn't", "is"),
        ("are not", "are"), ("aren't", "are"),
        ("was not", "was"), ("wasn't", "was"),
        ("were not", "were"), ("weren't", "were"),
        ("will not", "will"), ("won't", "will"),
        ("cannot", "can"), ("can't", "can"),  # "cannot" is one word
        ("could not", "could"), ("couldn't", "could"),
        ("should not", "should"), ("shouldn't", "should"),
        ("would not", "would"), ("wouldn't", "would"),
        ("do not", "do"), ("don't", "do"),
        ("does not", "does"), ("doesn't", "does"),
        ("did not", "did"), ("didn't", "did"),
        ("have not", "have"), ("haven't", "have"),
        ("has not", "has"), ("hasn't", "has"),
        ("had not", "had"), ("hadn't", "had"),
        ("is", "is not"),
        ("are", "are not"),
        ("was", "was not"),
        ("were", "were not"),
        ("will", "will not"),
        ("can", "cannot"),
        ("could", "could not"),
        ("should", "should not"),
        ("would", "would not"),
        ("do", "do not"),
        ("does", "does not"),
        ("did", "did not"),
        ("have", "have not"),
        ("has", "has not"),
        ("had", "had not"),
    ]
    placeholders = {}
    temp_s = s

    for i, (pos, neg) in enumerate(pairs):
        placeholder = f"__PLACEHOLDER_{i}__"
        # To avoid issues with word boundaries (e.g., replacing "is" in "this"),
        # we can add spaces, but a regex approach would be even more robust.
        # For this string replacement method, we check for the negative form first.
        if f" {neg} " in f" {temp_s} ":
            temp_s = temp_s.replace(neg, placeholder)
            placeholders[placeholder] = pos
        elif f" {pos} " in f" {temp_s} ":
            temp_s = temp_s.replace(pos, placeholder)
            placeholders[placeholder] = neg

    # Now, substitute the placeholders back with their final values
    final_s = temp_s
    for placeholder, final_word in placeholders.items():
        final_s = final_s.replace(placeholder, final_word)

    return final_s


def homophone_swap(s):
    """
    Finds and randomly swaps common English homophones in a sentence.
    """
    homophone_groups = [
        ("affect", "effect"),
        ("ale", "ail"),
        ("ate", "eight"),
        ("buy", "by", "bye"),
        ("cell", "sell"),
        ("cent", "scent", "sent"),
        ("coarse", "course"),
        ("complement", "compliment"),
        ("dam", "damn"),
        ("dear", "deer"),
        ("flour", "flower"),
        ("for", "four"),
        ("hear", "here"),
        ("hour", "our"),
        ("its", "it's"),
        ("knew", "new"),
        ("knight", "night"),
        ("know", "no"),
        ("lead", "led"),
        ("meat", "meet"),
        ("one", "won"),
        ("pair", "pear"),
        ("peace", "piece"),
        ("principal", "principle"),
        ("rain", "reign", "rein"),
        ("right", "write", "rite"),
        ("sea", "see"),
        ("son", "sun"),
        ("steal", "steel"),
        ("tail", "tale"),
        ("than", "then"),
        ("their", "there", "they're"),
        ("to", "too", "two"),
        ("wait", "weight"),
        ("weak", "week"),
        ("wear", "where"),
        ("weather", "whether"),
        ("which", "witch"),
        ("wood", "would"),
        ("your", "you're"),
    ]

    # Create a mapping from each word to its group
    word_to_group = {word: group for group in homophone_groups for word in group}

    words = s.split()
    swapped_words = []

    for word in words:
        # Clean the word of punctuation for lookup
        clean_word = re.sub(r'[^\w\s]', '', word).lower()

        if clean_word in word_to_group:
            group = word_to_group[clean_word]
            # Choose a different word from the group
            choices = [h for h in group if h != clean_word]
            if choices:
                # Re-apply original capitalization if the first letter was uppercase
                swap_with = random.choice(choices)
                if word[0].isupper():
                    swap_with = swap_with.capitalize()

                # Re-apply punctuation
                punctuation = word[len(clean_word):]
                swapped_words.append(swap_with + punctuation)
            else:
                swapped_words.append(word)
        else:
            swapped_words.append(word)

    return " ".join(swapped_words)


def inject_ambiguous_modifier(s):
    """
    Injects a prepositional phrase into a sentence to create scope ambiguity.
    """
    # Expanded list of ambiguous modifiers
    modifiers = [
        "with a telescope",
        "on the hill",
        "in the park",
        "with a friend",
        "from a distance",
        "in a red car",
        "on the phone",
        "with a blue hat",
        "in the kitchen",
        "behind the building",
        "using binoculars",
        "in a loud voice",
        "from the newspaper",
        "without a ticket",
        "on the television",
        "near the river",
    ]

    doc = nlp(s)

    # Find the main verb and its object
    root_verb = None
    dobj = None
    for token in doc:
        if token.dep_ == "ROOT" and token.pos_ == "VERB":
            root_verb = token
        if token.dep_ == "dobj": # Direct object
            dobj = token

    # If we have a direct object, inject the phrase after it
    if dobj:
        first_part = doc[:dobj.i + 1].text
        last_part = doc[dobj.i + 1:].text

        return f"{first_part} {random.choice(modifiers)}{last_part}"

    # Fallback if no direct object is found
    # (Using a simple phrase adder as defined in a previous response)
    return f"Reportedly, {s.lower()}"


def add_contradiction_flip(s):
    """
    Analyzes a sentence to find the main action and adds a phrase that contradicts it.
    """
    # Remove period at the end if it exists, to make appending easier
    if s.endswith("."):
        s = s[:-1]

    doc = nlp(s)

    root_verb = None
    subject = None

    # Find the root verb (the main action)
    for token in doc:
        if token.dep_ == "ROOT" and token.pos_ == "VERB":
            root_verb = token
            break # Assume the first root verb is the main one

    if root_verb:
        # Find the subject of that verb
        for child in root_verb.children:
            if "subj" in child.dep_:
                subject = child
                break

    # If we found the core components, build the contradiction
    if root_verb and subject:
        # Use the verb's base form (lemma) for correct negation
        verb_lemma = root_verb.lemma_

        # Construct the contradictory phrase
        contradiction = f", but {subject.text} did not {verb_lemma} at all."
        return s + contradiction
    else:
        # Fallback for sentences it can't parse easily
        return s + ", but the opposite happened."


def random_non_sequitur(s):
    """
    Appends a randomly chosen non-sequitur to the end of a sentence.
    """
    # Remove the period to make appending easier
    if s.endswith("."):
        s = s[:-1]

    phrases = [
        ", therefore all giraffes are excellent plumbers.",
        ", which explains why clocks run backwards on Tuesdays.",
        ", meaning the ocean is actually made of soup.",
        ", and that's how you bake a cake out of whispers.",
        ", so it's a well-known fact that clouds are made of cotton candy.",
        ", proving that cats are secretly plotting to overthrow the government.",
        ", which is why you should never trust a talking squirrel.",
    ]

    return s + random.choice(phrases)


def thematic_non_sequitur(s):
    """
    Finds a noun in a sentence and connects it to an absurd, unrelated predicate.
    """
    if s.endswith("."):
        s = s[:-1]

    doc = nlp(s)

    # Find all nouns in the sentence
    nouns = [token.text for token in doc if token.pos_ == "NOUN"]

    predicates = [
        "is a master of origami",
        "secretly dreams of being a cloud",
        "can solve a Rubik's Cube in under three seconds",
        "is known for its advanced calculus skills",
        "invented the color blue",
        "is fluent in three different types of dolphin calls",
    ]

    if nouns:
        # Pick a random noun from the sentence and a random predicate
        chosen_noun = random.choice(nouns)
        chosen_predicate = random.choice(predicates)

        return f"{s}, which is why that {chosen_noun} {chosen_predicate}."
    else:
        # Fallback to the simple method if no nouns are found
        return random_non_sequitur(s)


def contradictory_quantifier(s):
    """
    Replaces words with their contradictory quantifiers in a string.

    Args:
        s: The input string.

    Returns:
        The modified string with the word replacements.
    """
    replacements = {
        "some": "all",
        "all": "none",
        "any": "no",
        "many": "few",
        "much": "little",
        "most": "least",
        "more": "less",
        "always": "never",
        "every": "no",
        "everyone": "no one",
        "everything": "nothing",
        "everywhere": "nowhere",
        "sometimes": "never",
        "often": "rarely",
        "plenty": "scarcity",
        "several": "one",
        "numerous": "few"
    }

    words = s.split()
    modified_words = []
    for word in words:
        # Check for the word in the replacements dictionary, making it case-insensitive
        lower_word = word.lower()
        replacement = replacements.get(lower_word)

        if replacement:
            # Preserve original capitalization if the original word was capitalized
            if word[0].isupper():
                modified_words.append(replacement.capitalize())
            else:
                modified_words.append(replacement)
        else:
            modified_words.append(word)

    return " ".join(modified_words)


rules = [
    ("contradiction", add_contradiction_flip),
    ("negation", negation_flip),
    ("ambiguity", inject_ambiguous_modifier),
    ("homophone", homophone_swap),
    ("non-sequitur", thematic_non_sequitur),
    ("quantifier", contradictory_quantifier),
    ("random_non_sequitur", random_non_sequitur)
]


# Replace the dataset generation cell with this modified version

def apply_rule_to_reasoning_steps(json_data, rule_func):
    """
    Apply a rule function to randomly selected reasoning steps in the JSON data
    """
    # Create a copy to avoid modifying the original
    modified_data = json_data.copy()
    
    reasoning_steps = modified_data.get("reasoning_gold", [])
    
    if not reasoning_steps:
        # If no reasoning steps, apply to problem statement
        modified_data["problem"] = rule_func(modified_data["problem"])
        modified_data["hallucination_injected"] = "problem"
    else:
        # Select a random reasoning step to modify
        step_index = random.randint(0, len(reasoning_steps) - 1)
        original_step = reasoning_steps[step_index]
        hallucinated_step = rule_func(original_step)
        reasoning_steps[step_index] = hallucinated_step
        modified_data["reasoning_gold"] = reasoning_steps
        modified_data["hallucination_injected"] = f"reasoning_step_{step_index}"
        modified_data["original_reasoning_step"] = original_step
        modified_data["hallucinated_reasoning_step"] = hallucinated_step
    
    return modified_data


# Generate dataset from JSON structures
def generate_json_dataset(json_sources, num_samples=200):
    dataset = []
    
    for i in range(num_samples):
        # Select a random JSON source and rule
        json_source = random.choice(json_sources)
        rule_name, rule_func = random.choice(rules)
        
        # Apply the rule to reasoning steps
        modified_json = apply_rule_to_reasoning_steps(json_source, rule_func)
        
        # Extract relevant information for the dataset
        source_text = json_source.get("problem", "") + " " + " ".join(json_source.get("reasoning_gold", []))
        hallucinated_text = modified_json.get("problem", "") + " " + " ".join(modified_json.get("reasoning_gold", []))
        
        intensity = round(random.uniform(0.3, 1.0), 2)
        
        dataset.append({
            "source_json": json_source,
            "modified_json": modified_json,
            "source_text": source_text,
            "hallucinated_text": hallucinated_text,
            "rule_type": rule_name,
            "intensity": intensity,
            "injection_location": modified_json.get("hallucination_injected", "unknown")
        })
    
    return pd.DataFrame(dataset)


# Example usage with your JSON structure
json_sources = [sample_json]  # You would have multiple JSON structures here

# Generate the dataset
df_json = generate_json_dataset(json_sources * 50, num_samples=200)  # Repeat sample for demo

# Show first few rows
print(df_json[["source_text", "hallucinated_text", "rule_type", "injection_location"]].head())

# Show dataset stats
print("\nRule type distribution:\n", df_json["rule_type"].value_counts())
print("\nInjection location distribution:\n", df_json["injection_location"].value_counts())


# Add this cell to save the JSON-based dataset

# Save the detailed JSON dataset
df_json.to_json("synthetic_hallucination_dataset_json3.json", orient="records", indent=2)

# Save a simplified CSV version for quick viewing
simplified_df = df_json[["source_text", "hallucinated_text", "rule_type", "intensity", "injection_location"]]
simplified_df.to_csv("synthetic_hallucination_dataset_simplified3.csv", index=False)

print("JSON dataset saved as synthetic_hallucination_dataset_json33.json")
print("Simplified CSV dataset saved as synthetic_hallucination_dataset_simplified.csv")


# Add this cell to demonstrate the injection on a single JSON example

def demonstrate_single_injection(json_data):
    """Demonstrate rule application on a single JSON example"""
    print("Original JSON:")
    print(json.dumps(json_data, indent=2))
    
    print("\n" + "="*50 + "\n")
    
    # Apply each rule type to show different effects
    for rule_name, rule_func in rules:
        print(f"Applying {rule_name} rule:")
        modified = apply_rule_to_reasoning_steps(json_data, rule_func)
        
        # Show what changed
        if "original_reasoning_step" in modified:
            print(f"  Original step: {modified['original_reasoning_step']}")
            print(f"  Modified step: {modified['hallucinated_reasoning_step']}")
        else:
            print(f"  Modified problem: {modified['problem']}")
        
        print(f"  Injection location: {modified['hallucination_injected']}")
        print("-" * 30)


# Demonstrate on the sample JSON
demonstrate_single_injection(sample_json)