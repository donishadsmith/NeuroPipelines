// @ts-check

const FORM = /** @type {HTMLElement} */ (document.getElementById("lookup_form"));
const SPINNER = /** @type {HTMLElement} */ (document.getElementById("spinner"));
const STATUS_TEXT = /** @type {HTMLElement} */ (document.getElementById("status"));
const TEXT_OUTPUT = /** @type {HTMLElement} */ (document.getElementById("text_output"));
const FIGURES = /** @type {HTMLElement} */ (document.getElementById("figures"));
const TRANSFORM_TITLE = /** @type {HTMLElement} */ (document.getElementById("transform_title"));
const TRANSFORM_TEXT = /** @type {HTMLElement} */ (document.getElementById("transform_text"));
const TEXT_TITLE = /** @type {HTMLElement} */ (document.querySelector("#text_section h2"));
const TEXT_SUBTITLE = /** @type {HTMLElement} */ (document.querySelector("#text_section .subtitle"));
const ERROR = /** @type {HTMLElement} */ (document.getElementById("error"));
const ERROR_MESSAGE = /** @type {HTMLElement} */ (document.getElementById("error_message"));
const VIEWER = /** @type {HTMLElement} */ (document.getElementById("viewer"));
const TEMPLATE_SPACE = /** @type {HTMLSelectElement} */ (document.getElementById("template_space"));
const TRANSFORM_METHOD = /** @type {HTMLSelectElement} */ (document.getElementById("transform_method"));
const TRANSFORM_FIELD = /** @type {HTMLCollectionOf<HTMLElement>} */ (document.getElementsByClassName("transform_method_field"));
const INPUT_ORIENTATION = /** @type {HTMLSelectElement} */ (document.getElementById("input_coordinate"));

/** @type {boolean} */
let SUBMISSION_IN_PROGRESS = false;

class PostRequest {
    /**
     * @param {number} x
     * @param {number} y
     * @param {number} z
     * @param {string} template_space
     * @param {string} transform_method
     * @param {string} input_orientation
     */
    constructor(x, y, z, template_space, transform_method, input_orientation) {
        this.x = x;
        this.y = y;
        this.z = z;
        this.template_space = template_space;
        this.transform_method = transform_method;
        this.input_orientation = input_orientation;
    }

    display() {
        console.log(`X: ${this.x}; Y: ${this.y} Z: ${this.z}; Coordinate Space: ${this.template_space}; Transform Method: ${this.transform_method}; Input Orientation: ${this.input_orientation}`);
    }

    /**
     * @returns {Object}
     */
    to_hashmap() {
        return {
            x: this.x,
            y: this.y,
            z: this.z,
            template_space: this.template_space,
            transform_method: this.transform_method,
            input_orientation: this.input_orientation
        }
    }
}

/**
 * @typedef {Object} RequestResult
 * @property {Response | null} response
 * @property {string | null} error_message
 */

/**
 * @param {PostRequest} post_request
 * @returns {Promise<RequestResult>}
 */
async function handle_request(post_request) {
    let response = null;
    let error_message = null;
    try {
        response = await fetch("/lookup", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify(post_request.to_hashmap())
        });

        if (!response.ok) {
            const detail = (await response.json()).detail;

            if (typeof detail === "string") {
                error_message = detail;
            } else if (Array.isArray(detail)) {
                error_message = detail.map((item) => item.msg).join("; ");
            } else {
                error_message = `Request failed with status ${response.status}.`;
            }
        }
    } catch(error) {
        error_message = error instanceof Error ? error.message : String(error);
    }

    return {response: response, error_message: error_message};
}

function reset_status() {
    SPINNER.hidden = true;
    STATUS_TEXT.textContent = "";
}

function reset_output() {
    TRANSFORM_TITLE.textContent = "";
    TRANSFORM_TEXT.textContent = "";
    TEXT_TITLE.textContent = "";
    TEXT_SUBTITLE.textContent = "";
    TEXT_SUBTITLE.hidden = true;
    TEXT_OUTPUT.textContent = "";
    FIGURES.replaceChildren();
    VIEWER.replaceChildren();
}

function update_transform_field() {
    TRANSFORM_FIELD[0].style.visibility = TEMPLATE_SPACE.value === "Talairach" ? "visible": "hidden";
}

/**
 * @param {PostRequest} post_request
 * @param {Response | null} response
 * @param {string | null} error_message
 */
async function render_content(post_request, response, error_message) {
    try {
        reset_output();

        if (error_message || !response) {
            ERROR.hidden = false;
            ERROR_MESSAGE.textContent = error_message;

            return;
        }

        let body = (await response.json());

        if (post_request.template_space.startsWith("MNI pediatric")) {
            TRANSFORM_TITLE.textContent = "MNI pediatric coordinate to MNI adult coordinate";
        } else if (post_request.template_space === "Talairach") {
            TRANSFORM_TITLE.textContent = "Talairach coordinate to MNI adult coordinate";
        } else if (post_request.input_orientation !== "RAS") {
            TRANSFORM_TITLE.textContent = "MNI adult coordinate in RAS orientation";
        }

        TRANSFORM_TEXT.textContent = body.coordinate_transform_text !== "Placeholder" ? body.coordinate_transform_text : "";

        const lookup_text = body.lookup_coordinate.join(", ");
        const is_converted = post_request.template_space !== "MNI adult" || post_request.input_orientation !== "RAS";

        let converted_text = "";
        if (is_converted) {
            converted_text = `converted from ${post_request.template_space} (${post_request.x}, ${post_request.y}, ${post_request.z}) in ${post_request.input_orientation} orientation`;

            if (post_request.template_space === "Talairach") {
                converted_text += ` using the ${post_request.transform_method} method`;
            }
        }

        TEXT_TITLE.textContent = `AFNI whereami output for MNI adult coordinate (${lookup_text})`;
        TEXT_SUBTITLE.textContent = converted_text;
        TEXT_SUBTITLE.hidden = !is_converted;

        TEXT_OUTPUT.textContent = body.afni_text;

        const viewer_subtitle = is_converted ? `<p class="subtitle">${converted_text}</p>` : "";

        VIEWER.insertAdjacentHTML("beforeend",
            `
                <p class="target">3D location of MNI adult coordinate (${lookup_text})</p>

                ${viewer_subtitle}

                ${body.iframe}

                <p>Note: The 3D visualization uses an adult brain, regardless of the selected coordinate space.</p>
            `
        )

        for (const figure of body.atlases) {
            if (!figure) {
                continue;
            }

            FIGURES.insertAdjacentHTML("beforeend",
            `
                <figure>
                    <img src="data:image/png;base64,${figure}">
                </figure>
            `
            );
        }

        if (body.atlases.some(Boolean)) {
            FIGURES.insertAdjacentHTML("beforeend",
            `
                <p>Note: The radius of each red sphere equals the distance to the closest label in that atlas.</p>
            `
            );
        }

    } catch (error) {
        console.error(error);
        ERROR.hidden = false;
        ERROR_MESSAGE.textContent = "Something went wrong showing the result.";
    } finally {
        reset_status();
        SUBMISSION_IN_PROGRESS = false;
    }
}

/**
 * @param {SubmitEvent} press
 */
async function handle_submission(press) {
    press.preventDefault();

    if (SUBMISSION_IN_PROGRESS) {
        return;
    }

    ERROR_MESSAGE.textContent = "";
    ERROR.hidden = true;
    SPINNER.hidden = false;
    STATUS_TEXT.textContent = "Running...";
    SUBMISSION_IN_PROGRESS = true;

    const post_request = new PostRequest(
        /** @type {HTMLInputElement} */ (document.getElementById("x")).valueAsNumber,
        /** @type {HTMLInputElement} */ (document.getElementById("y")).valueAsNumber,
        /** @type {HTMLInputElement} */ (document.getElementById("z")).valueAsNumber,
        /** @type {HTMLSelectElement} */ (TEMPLATE_SPACE).value,
        /** @type {HTMLSelectElement} */ (TRANSFORM_METHOD).value,
        INPUT_ORIENTATION.value,
    );

    post_request.display();

    const { response, error_message } = await handle_request(post_request);

    render_content(post_request, response, error_message);
}

(() => {
    update_transform_field();

    TEMPLATE_SPACE.addEventListener("change", update_transform_field);

    FORM.addEventListener("submit", handle_submission);
})();
