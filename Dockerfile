# ================================================================
# RAKSHA-NETRA — OPS 3 Docker Prototype (Raspberry Pi Optimized)
# ================================================================

FROM python:3.11-slim-bullseye

# 1. Install System Dependencies for RTL-SDR and DSP
RUN apt-get update && apt-get install -y --no-install-recommends \
    librtlsdr-dev \
    libusb-1.0-0-dev \
    pkg-config \
    cmake \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 2. Prevent RTL-SDR from being claimed by the kernel (DVB driver)
# This is usually done on the host, but we include it here as a reminder
RUN echo "blacklist dvb_usb_rtl28xxu" > /etc/modprobe.d/blacklist-rtl.conf

# 3. Set up workspace
WORKDIR /app
COPY requirements.txt .

# 4. Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy project files
COPY . .

# 6. Expose the Tactical Dashboard port
EXPOSE 5000

# 7. Runtime environment variables
ENV PYTHONUNBUFFERED=1
ENV SDR_DEVICE_INDEX=0

# 8. Start-up Command
# Runs the dashboard and the high-speed scanner in parallel
CMD ["sh", "-c", "python scanner.py --high-speed & python app.py"]
