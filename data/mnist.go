package data

import (
	"compress/gzip"
	"encoding/binary"
	"fmt"
	"io"
	"os"

	"github.com/arifidris1103/autograd_engine/tensor"
)

const ImageSize = 28 * 28 // 784 pixels per image

// Dataset holds all the images and their correct digits.
type Dataset struct {
	N      int    // how many images
	Pixels []byte // every image back to back, 784 bytes each
	Labels []int  // the correct digit (0–9) for each image
}

// LoadMNIST reads an image file and its matching label file.
func LoadMNIST(imagesPath, labelsPath string) (*Dataset, error) {
	imgBytes, err := readGzip(imagesPath)
	if err != nil {
		return nil, err
	}
	lblBytes, err := readGzip(labelsPath)
	if err != nil {
		return nil, err
	}

	// Image file header: magic (2051), count, rows, cols — 4 bytes each.
	if magic := binary.BigEndian.Uint32(imgBytes[0:4]); magic != 2051 {
		return nil, fmt.Errorf("%s: not an MNIST image file (magic %d)", imagesPath, magic)
	}
	n := int(binary.BigEndian.Uint32(imgBytes[4:8]))
	rows := int(binary.BigEndian.Uint32(imgBytes[8:12]))
	cols := int(binary.BigEndian.Uint32(imgBytes[12:16]))
	if rows*cols != ImageSize {
		return nil, fmt.Errorf("%s: images are %dx%d, expected 28x28", imagesPath, rows, cols)
	}

	// Label file header: magic (2049), count — 4 bytes each.
	if magic := binary.BigEndian.Uint32(lblBytes[0:4]); magic != 2049 {
		return nil, fmt.Errorf("%s: not an MNIST label file (magic %d)", labelsPath, magic)
	}
	if nl := int(binary.BigEndian.Uint32(lblBytes[4:8])); nl != n {
		return nil, fmt.Errorf("%d images but %d labels", n, nl)
	}

	labels := make([]int, n)
	for i := range labels {
		labels[i] = int(lblBytes[8+i])
	}

	return &Dataset{N: n, Pixels: imgBytes[16:], Labels: labels}, nil
}

// Image returns the 784 raw pixels (0–255) of image i.
func (d *Dataset) Image(i int) []byte {
	return d.Pixels[i*ImageSize : (i+1)*ImageSize]
}

// readGzip opens a .gz file and returns everything inside it.
func readGzip(path string) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	gz, err := gzip.NewReader(f)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	defer gz.Close()

	return io.ReadAll(gz)
}

// Batch turns the chosen images into a grid (one row per image, pixels
// scaled to 0–1) and returns their labels.
func (d *Dataset) Batch(indices []int) (*tensor.Tensor, []int) {
	x := tensor.New(len(indices), ImageSize)
	labels := make([]int, len(indices))
	for row, i := range indices {
		for c, p := range d.Image(i) {
			x.Data[row*ImageSize+c] = float64(p) / 255
		}
		labels[row] = d.Labels[i]
	}
	return x, labels
}
