# https://afni.nimh.nih.gov/pub/dist/doc/htmldoc/background_install/install_instructs/steps_linux_ubuntu24.html

FROM ubuntu:26.04

ARG TARGETARCH

ENV DEBIAN_FRONTEND=noninteractive
ENV LANG=en_GB.UTF-8

RUN apt update -y && \
    apt upgrade -y && \
    apt install -y software-properties-common curl ca-certificates locales && \
    locale-gen en_GB.UTF-8

RUN curl -fsSL https://cloud.r-project.org/bin/linux/ubuntu/marutter_pubkey.asc \
        -o /etc/apt/trusted.gpg.d/cran_ubuntu_key.asc && \
    echo "deb https://cloud.r-project.org/bin/linux/ubuntu resolute-cran40/" \
        > /etc/apt/sources.list.d/cran.list

RUN add-apt-repository universe && \
    apt update -y && \
    apt upgrade -y && \
    apt install -y \
    tcsh \
    xfonts-base \
    libssl-dev \
    python-is-python3 \
    python3-matplotlib \
    python3-numpy  \
    python3-flask \
    python3-flask-cors \
    python3-pil \
    gsl-bin \
    netpbm \
    gnome-tweaks \
    libjpeg62 \
    xvfb \
    xterm \
    vim \
    gedit \
    evince \
    eog \
    libglu1-mesa-dev \
    libglw1-mesa-dev \
    libxm4 \
    build-essential \
    libcurl4-openssl-dev \
    libxml2-dev \
    libgfortran-14-dev \
    libgomp1 \
    gnome-terminal \
    nautilus \
    firefox \
    xfonts-100dpi \
    r-base-dev \
    cmake \
    bc \
    git \
    libgdal-dev \
    libopenblas-dev \
    libnode-dev \
    libudunits2-dev && \
    ln -sf /usr/bin/python3 /usr/bin/python && \
    rm -rf /var/lib/apt/lists/*

ENV AFNI_DIR=/opt/afni

# Based on tcsh @update.afni.binaries -help
# -bindir ABIN          : set AFNI binary directory to ABIN
RUN if [ "$TARGETARCH" = "arm64" ]; then PACKAGE=linux_ubuntu_26_ARM; else PACKAGE=linux_ubuntu_26_64; fi && \
    curl -fsSLO https://afni.nimh.nih.gov/pub/dist/bin/misc/@update.afni.binaries && \
    tcsh @update.afni.binaries -package "$PACKAGE" -do_extras -bindir "$AFNI_DIR"

ENV PATH=$AFNI_DIR:$PATH
ENV R_LIBS=$AFNI_DIR/R

RUN set -e; \
    if [ "$TARGETARCH" = "arm64" ]; then ARCHITECTURE=ARM; else ARCHITECTURE=x86; fi; \
    LIBS_URL=https://afni.nimh.nih.gov/pub/dist/tgz/package_libs; \
    LIBS_FILE=$(curl -fsSL "${LIBS_URL}/" | grep -oE "linux_ubuntu_26_${ARCHITECTURE}_R-[0-9.]+_libs\.tgz" | sort -uV | tail -n 1); \
    AFNI_R=$(echo "$LIBS_FILE" | sed -E 's/.*_R-([0-9.]+)_libs\.tgz/\1/'); \
    AVAILABLE_R=$(Rscript -e 'cat(as.character(getRversion()))'); \
    if [ "$(echo "$AFNI_R" | cut -d. -f1,2)" != "$(echo "$AVAILABLE_R" | cut -d. -f1,2)" ]; then \
        echo "ERROR: installed R ${AVAILABLE_R} does not match AFNI's R ${AFNI_R}" >&2; exit 1; \
    fi; \
    mkdir -p "${R_LIBS}"; \
    curl -fL -o /tmp/afni_r.tgz "${LIBS_URL}/${LIBS_FILE}"; \
    tar -xzf /tmp/afni_r.tgz -C "${R_LIBS}"; \
    rm /tmp/afni_r.tgz

CMD ["bash"]
