import numpy as np


def string_to_binary_stream(text: str) -> np.ndarray:
    """Convert a string to an 8-bit binary stream."""
    return np.array(
        [int(bit) for ch in text for bit in format(ord(ch), "08b")],
        dtype=np.uint8
    )


def binary_stream_to_string(binary_stream: np.ndarray) -> str:
    """Convert a binary stream to a string."""
    length = (len(binary_stream) // 8) * 8
    binary_stream = binary_stream[:length]

    chars = []
    for i in range(0, length, 8):
        byte_str = "".join(str(int(bit)) for bit in binary_stream[i:i + 8])
        chars.append(chr(int(byte_str, 2)))
    return "".join(chars)


def spiral_write(bits: np.ndarray, matrix_size: int) -> np.ndarray:
    """Write bits into a square matrix in spiral order from the center."""
    qr_matrix = np.ones((matrix_size, matrix_size), dtype=np.uint8)

    center = matrix_size // 2 - 1
    x, y = center, center
    directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    direction_idx = 0
    step = 1
    k = 0
    total_bits = len(bits)

    while k < total_bits:
        for _ in range(2):
            dx, dy = directions[direction_idx]
            for _ in range(step):
                if 0 <= x < matrix_size and 0 <= y < matrix_size and k < total_bits:
                    qr_matrix[x, y] = bits[k]
                    k += 1
                x += dx
                y += dy
            direction_idx = (direction_idx + 1) % 4
        step += 1

    return qr_matrix


def spiral_read(qr_matrix: np.ndarray) -> np.ndarray:
    """Read a square matrix in spiral order from the center."""
    matrix_size = qr_matrix.shape[0]
    center = matrix_size // 2 - 1
    x, y = center, center

    directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    direction_idx = 0
    step = 1

    bits = []
    max_count = matrix_size * matrix_size
    count = 0

    while count < max_count:
        for _ in range(2):
            dx, dy = directions[direction_idx]
            for _ in range(step):
                if 0 <= x < matrix_size and 0 <= y < matrix_size:
                    bits.append(int(qr_matrix[x, y]))
                    count += 1
                    if count >= max_count:
                        break
                x += dx
                y += dy
            direction_idx = (direction_idx + 1) % 4
            if count >= max_count:
                break
        step += 1

    return np.array(bits, dtype=np.uint8)


def xor_encrypt_bits(data_bits: np.ndarray, key_bits: np.ndarray) -> np.ndarray:
    """Encrypt or decrypt bits with XOR."""
    min_len = min(len(data_bits), len(key_bits))
    data_bits = data_bits[:min_len]
    key_bits = key_bits[:min_len]
    return np.bitwise_xor(data_bits, key_bits)


def self_code(data: str, password: str, matrix_size: int = 14) -> np.ndarray:
    """Encode a string into a spiral matrix with XOR encryption."""
    data_bits = string_to_binary_stream(data)
    password_bits = string_to_binary_stream(password)
    encoded_bits = xor_encrypt_bits(data_bits, password_bits)
    return spiral_write(encoded_bits, matrix_size)


def self_decode(qr_matrix: np.ndarray, password: str) -> str:
    """Decode a string from a spiral matrix with XOR decryption."""
    encoded_bits = spiral_read(qr_matrix)
    password_bits = string_to_binary_stream(password)
    decoded_bits = xor_encrypt_bits(encoded_bits, password_bits)
    return binary_stream_to_string(decoded_bits)


def self_code_bit(data_bits: np.ndarray, password_bits: np.ndarray, matrix_size: int = 14) -> np.ndarray:
    """Encode a bit stream into a spiral matrix with XOR encryption."""
    encoded_bits = xor_encrypt_bits(data_bits, password_bits)
    return spiral_write(encoded_bits, matrix_size)


def self_decode_bit(qr_matrix: np.ndarray, password_bits: np.ndarray) -> np.ndarray:
    """Decode a bit stream from a spiral matrix with XOR decryption."""
    encoded_bits = spiral_read(qr_matrix)
    return xor_encrypt_bits(encoded_bits, password_bits)


if __name__ == "__main__":
    data = "of technology     "
    password = "012345678901234557"

    qr_matrix = self_code(data, password, matrix_size=14)
    decoded_text = self_decode(qr_matrix, password)

    print("Decoded text:", repr(decoded_text))
    print("Match:", data == decoded_text)